"""Fixed seed42, final-epoch bidirectional Run1/Run2 validation on CUDA.

Only this new script is needed. Existing baseline functions/defaults are reused
unchanged. --pilot-only trains S001's two directions without reading historical
CV or Run3 scores. --resume reuses the completed pilot, then finishes all runs.
Historical Run3 scores are read only after all planned directions have finished;
they never enter training, stopping, checkpoint choice or hyperparameters.
"""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import torch

from data_utils import load_run, extract_trials
from evaluate import ROOT, _prepare_runtime, _save_json, _train_run, protocol_config
from model import EEGNet
from preprocess import bandpass_filter, zscore_per_trial
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects
from test_model import make_loader, require_finite


OUTPUT = ROOT / "reports" / "cross_run_protocol"
EPOCHS, SEED, GPU_BUDGET_SECONDS = 100, 42, 40 * 60
SIMILAR_RHO_THRESHOLD = .05
DIRECTIONS = (("run1_to_run2", 1, 2), ("run2_to_run1", 2, 1))
DETAIL_COLUMNS = ["subject", "direction", "train_n", "val_n", "ba", "auc", "pred_0", "pred_1"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def frozen_config():
    return {"epochs": EPOCHS, "seed": SEED, "source_baseline": protocol_config(),
            "directions": [item[0] for item in DIRECTIONS], "reported_state": "last_state",
            "usable_rho": .5, "unusable_below_rho": .3, "similar_rho_threshold": SIMILAR_RHO_THRESHOLD,
            "gpu_budget_seconds": GPU_BUDGET_SECONDS, "no_run3_in_training": True}


def load_single_run(subject, run):
    """Load only the named Run1 or Run2; never call load_subject/load_data."""
    if run not in (1, 2):
        raise ValueError("This protocol may load only Run1 and Run2 EEG.")
    path = ROOT / "Training set" / f"{subject}-{run:03d}_eeg.csv"
    df, columns = load_run(path)
    raw, labels, offsets = extract_trials(df, columns)
    X = zscore_per_trial(bandpass_filter(raw, low=8., high=30.))
    if X.dtype != np.float32 or X.shape != (len(labels), 8, 1250) or not np.isfinite(X).all():
        raise ValueError(f"{subject} Run{run}: invalid preprocessed EEG.")
    print(f"{subject} Run{run}: X={X.shape}, y={labels.shape}, "
          f"counts[rest,move]={np.bincount(labels, minlength=2).tolist()}, finite=True", flush=True)
    return X, labels, {"path": str(path.relative_to(ROOT)), "sha256": sha256(path),
                       "n": len(labels), "counts": np.bincount(labels, minlength=2).tolist(), "offsets": offsets}


@torch.inference_mode()
def final_metrics(checkpoint_path, X, y):
    """Measure only final epoch weights, preserving the original batch size."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint["epochs"] != EPOCHS:
        raise AssertionError("Incomplete checkpoint epoch budget.")
    model = EEGNet(**checkpoint["model_config"]).to("cuda").eval()
    model.load_state_dict(checkpoint["last_state"], strict=True)
    if sum(value.numel() for value in model.parameters()) != 2482:
        raise AssertionError("Baseline EEGNet parameter count changed.")
    truth, probabilities, predictions = [], [], []
    for values, labels in make_loader(X, y, 16, shuffle=False):
        logits = model(values.to("cuda", non_blocking=True))
        require_finite((logits,), "cross-run final logits")
        truth.extend(labels.tolist())
        probabilities.extend(logits.softmax(-1)[:, 1].cpu().tolist())
        predictions.extend(logits.argmax(-1).cpu().tolist())
    counts = np.bincount(predictions, minlength=2)
    ba, auc = float(balanced_accuracy_score(truth, predictions)), float(roc_auc_score(truth, probabilities))
    if not np.isfinite([ba, auc]).all():
        raise FloatingPointError("Nonfinite final BA/AUC.")
    return {"ba": ba, "auc": auc, "pred_0": int(counts[0]), "pred_1": int(counts[1])}


def train_direction(subject, direction, train, validation, output):
    X, y = train[:2]
    X_val, y_val = validation[:2]
    common = {"subject": subject, "direction": direction, "train_n": len(y), "val_n": len(y_val),
              "train_run": train[2], "val_run": validation[2]}
    if set(np.unique(y_val)) != {0, 1}:
        reason = f"Validation labels must contain both rest/move; found {np.unique(y_val).tolist()}"
        print(f"INVALID {subject} {direction}: {reason}", flush=True)
        return {**common, "status": "invalid", "reason": reason, "ba": None, "auc": None,
                "pred_0": None, "pred_1": None, "seconds": 0.}
    print(f"\nSTART {subject} {direction}: train={len(y)}, val={len(y_val)}, seed=42, 100 epochs", flush=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    run = _train_run(subject, (X, y, X_val, y_val), SEED, EPOCHS,
                     f"cross_{direction}_seed42_100epochs", output)
    losses = [record["train_loss"] for record in run["history"]]
    if [record["epoch"] for record in run["history"]] != list(range(1, EPOCHS + 1)):
        raise AssertionError("An epoch was skipped or early stopping occurred.")
    if not run["all_finite"] or not np.isfinite(losses).all():
        raise FloatingPointError("Nonfinite training losses.")
    metrics = final_metrics(output / run["checkpoint"], X_val, y_val)
    if metrics["ba"] != run["final_val_ba"] or [metrics["pred_0"], metrics["pred_1"]] != run["val_prediction_counts"]:
        raise AssertionError("Final-checkpoint evaluation differs from epoch100.")
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    print(f"DONE {subject} {direction}: BA={metrics['ba']:.8f}, AUC={metrics['auc']:.8f}, "
          f"pred={[metrics['pred_0'], metrics['pred_1']]}, epochs=100, finite=True, seconds={seconds:.3f}", flush=True)
    return {**common, **metrics, "status": "complete", "seconds": seconds, "run": run}


def save_tables(state, output):
    rows = [{key: record[key] for key in DETAIL_COLUMNS} for record in state["directions"]]
    detail = pd.DataFrame(rows, columns=DETAIL_COLUMNS)
    detail.to_csv(output / "cross_run.csv", index=False, encoding="utf-8-sig")
    summary = []
    for subject in sorted({row["subject"] for row in rows}):
        entries = {row["direction"]: row["ba"] for row in rows if row["subject"] == subject}
        a, b = entries.get("run1_to_run2"), entries.get("run2_to_run1")
        summary.append({"subject": subject, "ba_run1_to_run2": a, "ba_run2_to_run1": b,
                        "mean_ba": (a + b) / 2 if a is not None and b is not None else None})
    frame = pd.DataFrame(summary, columns=["subject", "ba_run1_to_run2", "ba_run2_to_run1", "mean_ba"])
    frame.to_csv(output / "cross_run_summary.csv", index=False, encoding="utf-8-sig")
    _save_json(output / "state.json", state)
    return frame


def conclusion(rho):
    if rho >= .5:
        return "跨 run 协议可用，后续模型选择以它为准"
    if rho < .3:
        return "Run1/Run2 之间的差异不能代理 Run3 的会话偏移"
    return "信号弱，建议先加 seed 43/44 复核再定"


def rank_analysis(frame):
    comparisons = (("a", "cross_mean_ba", "run3_ba"), ("b", "random_cv_mean_ba", "run3_ba"),
                   ("c", "cross_mean_ba", "random_cv_mean_ba"))
    correlations = {}
    for name, left, right in comparisons:
        result = spearmanr(frame[left], frame[right])
        if not np.isfinite([result.statistic, result.pvalue]).all():
            raise ValueError("Undefined Spearman correlation (e.g. a constant score vector).")
        correlations[name] = {"rho": float(result.statistic), "pvalue": float(result.pvalue), "n": len(frame)}
    metrics = []
    for column in ("cross_mean_ba", "random_cv_mean_ba", "run3_ba"):
        values = frame[column].to_numpy()
        metrics.append({"metric": column, "n": len(values), "median": float(np.median(values)),
                        "min": float(values.min()), "max": float(values.max())})
    differences = []
    for column in ("cross_minus_run3", "random_cv_minus_run3"):
        values = frame[column].to_numpy()
        differences.append({"difference": column, "n": len(values), "mean": float(values.mean()),
                            "std_ddof1": float(values.std(ddof=1)), "min": float(values.min()),
                            "q25": float(np.quantile(values, .25)), "median": float(np.median(values)),
                            "q75": float(np.quantile(values, .75)), "max": float(values.max())})
    a, b = correlations["a"]["rho"], correlations["b"]["rho"]
    close = abs(a - b) < SIMILAR_RHO_THRESHOLD
    if close and a >= .5 and b >= .5:
        comparison_sentence = "随机 KFold 已经够用：两个代理的排序相关性均达到0.5，且差异很小。"
    elif close:
        comparison_sentence = "随机 KFold 同样不够用：两种代理的排序相关性差异很小，未同时达到可靠代理的0.5阈值。"
    else:
        comparison_sentence = (f"两者相关系数相差{abs(a-b):.6f}，不满足预先固定的“小于0.05”标准；"
                               + ("跨 run 的排序相关性更高。" if a > b else "随机 KFold 的排序相关性更高。"))
    return {"correlations": correlations, "distributions": metrics, "difference_distributions": differences,
            "abs_rho_a_minus_b": abs(a - b), "similar_correlations": close,
            "conclusion": conclusion(a), "kfold_comparison": comparison_sentence}


def read_references_at_end(summary, state):
    """Called once, after training is complete; consumes historical scalar scores."""
    if not state["training_complete"] or state["reference_scores_read"]:
        raise RuntimeError("Historical scores may be read once, only after training.")
    rows, hashes = [], {}
    for row in summary.dropna(subset=["mean_ba"]).to_dict("records"):
        subject = row["subject"]
        cv_path = ROOT / "reports" / "evaluation_protocol" / f"{subject}_cv.json"
        run3_path = ROOT / "reports" / "evaluation_protocol" / f"{subject}_run3.json"
        cv = json.loads(cv_path.read_text(encoding="utf-8"))
        historical = json.loads(run3_path.read_text(encoding="utf-8"))
        run3 = next(record for record in historical["runs"] if record["seed"] == SEED)
        if cv["epochs"] != EPOCHS or cv["n_folds"] != 5 or run3["epochs"] != EPOCHS:
            raise ValueError("Historical scores have different epoch/fold budgets.")
        rows.append({"subject": subject, "cross_mean_ba": row["mean_ba"],
                     "random_cv_mean_ba": cv["mean_ba"], "run3_ba": run3["final_val_ba"],
                     "cross_minus_run3": row["mean_ba"] - run3["final_val_ba"],
                     "random_cv_minus_run3": cv["mean_ba"] - run3["final_val_ba"]})
        hashes[str(cv_path.relative_to(ROOT))] = sha256(cv_path)
        hashes[str(run3_path.relative_to(ROOT))] = sha256(run3_path)
    state["reference_scores_read"] = True
    state["reference_sha256"] = hashes
    return pd.DataFrame(rows)


def markdown_table(frame):
    """Render a plain Markdown table without adding the optional tabulate package."""
    def cell(value):
        return f"{value:.6f}" if isinstance(value, (float, np.floating)) else str(value)
    return "\n".join(["| " + " | ".join(map(str, frame.columns)) + " |",
                       "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
                      + ["| " + " | ".join(cell(value) for value in row) + " |"
                         for row in frame.itertuples(index=False, name=None)])


def write_report(state, summary, comparison, analysis, output):
    correlations = [{"比较": name, "Spearman rho": value["rho"], "p值": value["pvalue"], "n": value["n"]}
                    for name, value in analysis["correlations"].items()]
    complete = [record for record in state["directions"] if record["status"] == "complete"]
    losses = [record["train_loss"] for run in complete for record in run["run"]["history"]]
    pilot = [record for record in complete if record["subject"] == "S001"]
    lines = ["# 跨 run 验证协议与 Run3 代理能力", "", analysis["conclusion"] + "。", "",
             analysis["kfold_comparison"], "", "## 固定协议与数据隔离", "",
             "Run1→Run2 和 Run2→Run1 双向训练；EEGNet默认结构（2482参数），"
             "8–30 Hz零相位带通后逐trial逐通道z-score。Adam lr=0.001、weight_decay=0、batch=16、"
             "CrossEntropyLoss、无类别权重、无scheduler、seed42、100 epoch、无早停、无AMP。"
             "沿用原训练函数的空间卷积/分类头max-norm约束、batch顺序和随机种子处理；"
             "所有BA/AUC使用最终第100个epoch的权重，未使用best checkpoint。", "",
             "训练和验证仅读取Run1/Run2。所有方向完成后，才一次性读取既有随机5-fold CV均值和"
             "seed42最终Run3 BA；没有重新读取Run3 CSV，也没有用Run3分数选择epoch、模型或训练超参数。", "",
             "S007缺Run2，跳过跨run。S006 Run1照实使用25条：两个方向训练/验证样本数分别为25/50和50/25。"
             "其他可用方向通常使用50条训练。本文只按跨被试相关性与排序一致性判断代理能力，"
             "不以训练样本数较少造成的绝对BA差距判协议失败。", "",
             "跨run只用于模型选择；最终提交模型仍须在该被试自己的Run1+2全量数据上训练。", "",
             "预先固定判据：(a)≥0.5为可用，(a)<0.3为不可代理，其余为弱信号；"
             "|rho(a)−rho(b)|<0.05定义为相关性差异很小。未根据最终结果改变判据。", "",
             "## 三组排序相关性", "",
             "(a) 跨run均值 vs Run3；(b) 随机CV均值 vs Run3；(c) 跨run均值 vs 随机CV均值。"
             "Spearman对并列值使用平均秩；三组分析使用相同的完整双向被试集合。", "",
             markdown_table(pd.DataFrame(correlations)), "",
             f"|rho(a)−rho(b)| = {analysis['abs_rho_a_minus_b']:.6f}。", "",
             "这里检验的是固定EEGNet配置下的跨被试排序关联；未直接检验同一被试上多个候选模型的选择一致性。", "",
             "## 三组BA分布（同一被试集合）", "", markdown_table(pd.DataFrame(analysis["distributions"])), "",
             "## 逐被试差值", "", markdown_table(comparison.rename(columns={"cross_mean_ba": "跨run均值",
                 "random_cv_mean_ba": "随机CV均值", "run3_ba": "Run3 seed42 BA",
                 "cross_minus_run3": "跨run均值−Run3", "random_cv_minus_run3": "随机CV−Run3"})), "",
             "## 两组差值分布", "", markdown_table(pd.DataFrame(analysis["difference_distributions"])), "",
             "## 完整性与耗时", "",
             f"完成{len(complete)}次训练，每次100个epoch，共{len(losses)}个有限epoch loss。"
             "所有有效验证方向均同时含rest和move；训练前检查，不满足时标invalid并跳过。", "",
             "S001试跑：" + "；".join(f"{run['direction']} {run['seconds']:.3f}秒" for run in pilot) + "。", "",
             f"累计GPU实验墙钟计时（含训练、验证、最终权重重读评分）{state['gpu_seconds']:.3f}秒"
             f"（{state['gpu_seconds']/60:.3f}分钟），上限40分钟。", "",
             "缺失/无效方向：", ""]
    lines += [f"- {subject}：{reason}" for subject, reason in state["skipped"].items()]
    lines += [f"- {run['subject']} {run['direction']}：invalid；{run['reason']}"
              for run in state["directions"] if run["status"] == "invalid"]
    lines += ["", "原有脚本、模型和预处理源码的SHA256均未变化；没有新增依赖，没有运行任何TTA变体。", "",
              "## 结果文件", "", "- [逐方向结果](./cross_run.csv)", "- [双向均值](./cross_run_summary.csv)",
              "- [控制台完整记录](./console.log)", "- [分析与完整性记录](./analysis.json)", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")


def run_protocol(pilot_only, resume, output):
    _prepare_runtime()
    config = frozen_config()
    state_path = output / "state.json"
    if resume:
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state["configuration"] != config:
            raise RuntimeError("Saved protocol differs from fixed settings.")
        if state.get("report_complete"):
            print("报告已完成；不重新训练或再次读取Run3分数。", flush=True)
            return
    else:
        if state_path.exists():
            raise RuntimeError("Existing results found; use --resume to preserve completed runs.")
        protected = list(ROOT.glob("*.py")) + [ROOT / "AGENTS.md", ROOT / "config.toml"]
        state = {"configuration": config, "directions": [], "skipped": {}, "gpu_seconds": 0.,
                 "training_complete": False, "reference_scores_read": False, "report_complete": False,
                 "source_sha256": {str(path): sha256(path) for path in protected if path.is_file()}}
    if any(sha256(Path(path)) != digest for path, digest in state["source_sha256"].items()):
        raise RuntimeError("Source changed after protocol registration.")
    print("FROZEN CONFIGURATION\n" + json.dumps(config, ensure_ascii=False, indent=2), flush=True)
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    print("最终报告前不读取历史CV/Run3分数；Run3不参与训练与选择。", flush=True)
    subjects = discover_subjects(ROOT / "Training set")
    if "S001" not in subjects:
        raise RuntimeError("S001 pilot data unavailable.")
    subjects = ["S001"] if pilot_only else ["S001"] + [subject for subject in subjects if subject != "S001"]
    for subject in subjects:
        done = {record["direction"] for record in state["directions"] if record["subject"] == subject}
        if len(done) == 2:
            print(f"REUSE {subject}: 已完成两个方向，均为100 epoch。", flush=True)
            continue
        missing = [run for run in (1, 2) if not (ROOT / "Training set" / f"{subject}-{run:03d}_eeg.csv").is_file()]
        if missing:
            state["skipped"][subject] = f"缺少Run{missing}，不进行跨run验证。"
            print(f"SKIP {subject}: {state['skipped'][subject]}", flush=True)
            save_tables(state, output)
            continue
        runs = {run: load_single_run(subject, run) for run in (1, 2)}
        for direction, train, validation in DIRECTIONS:
            if direction in done:
                continue
            completed = [record["seconds"] for record in state["directions"] if record["status"] == "complete"]
            reserve = max(completed, default=0.)
            if state["gpu_seconds"] + reserve > GPU_BUDGET_SECONDS:
                raise RuntimeError("40-minute GPU budget cannot safely fit another complete run.")
            record = train_direction(subject, direction, runs[train], runs[validation], output)
            state["directions"].append(record)
            state["gpu_seconds"] += record["seconds"]
            save_tables(state, output)
            if state["gpu_seconds"] > GPU_BUDGET_SECONDS:
                raise RuntimeError("GPU budget exceeded.")
        if subject == "S001":
            seconds = [record["seconds"] for record in state["directions"] if record["subject"] == "S001"]
            estimate = max(seconds) * 32
            state["pilot_seconds"] = seconds
            state["pilot_conservative_32_run_estimate_seconds"] = estimate
            save_tables(state, output)
            print(f"S001 PILOT seconds={seconds}; conservative 32-run estimate={estimate/60:.3f}min; budget=40min", flush=True)
            if estimate > GPU_BUDGET_SECONDS:
                raise RuntimeError("Pilot estimate exceeds the requested budget.")
    if pilot_only:
        print("PILOT COMPLETE；历史CV和Run3分数尚未读取；使用 --resume 继续其余方向。", flush=True)
        return
    expected = 2 * (len(subjects) - len(state["skipped"]))
    if len(state["directions"]) != expected:
        raise AssertionError("Some planned directions are missing.")
    state["training_complete"] = True
    summary = save_tables(state, output)
    comparison = read_references_at_end(summary, state)
    analysis = rank_analysis(comparison)
    unchanged = all(sha256(Path(path)) == digest for path, digest in state["source_sha256"].items())
    if not unchanged:
        raise AssertionError("Existing source files were changed.")
    analysis.update(protected_sources_unchanged=unchanged, gpu_seconds=state["gpu_seconds"],
                    completed_directions=sum(record["status"] == "complete" for record in state["directions"]),
                    epoch_losses=sum(len(record["run"]["history"]) for record in state["directions"] if record["status"] == "complete"),
                    skipped=state["skipped"])
    _save_json(output / "analysis.json", analysis)
    print("\nCROSS RUN SUMMARY\n" + summary.to_string(index=False), flush=True)
    print("\nFINAL SINGLE REPORT: CROSS RUN / RANDOM CV / RUN3\n" + comparison.to_string(index=False), flush=True)
    print("CORRELATIONS:", analysis["correlations"], flush=True)
    print("DISTRIBUTIONS:", analysis["distributions"], flush=True)
    print("DIFFERENCES:", analysis["difference_distributions"], flush=True)
    print(analysis["conclusion"], flush=True)
    print(analysis["kfold_comparison"], flush=True)
    write_report(state, summary, comparison, analysis, output)
    state["report_complete"] = True
    _save_json(state_path, state)
    print(f"COMPLETE: GPU experiment seconds={state['gpu_seconds']:.3f}; report={output / 'report.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "console.log").open("a", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)), contextlib.redirect_stderr(Transcript(sys.stderr, handle)):
            run_protocol(args.pilot_only, args.resume, OUTPUT)


if __name__ == "__main__":
    main()
