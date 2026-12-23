"""Fixed-budget seed, paired-bootstrap, and equal-budget CV measurements."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from benchmark_training import BATCH_SIZE, LEARNING_RATE, load_data
from diagnose_training import (cv_folds, evaluate_class_details, seed_run,
                               train_diagnostic, write_table)
from model import EEGNet
from test_model import make_loader


ROOT = Path(__file__).resolve().parent
SUBJECTS = ("S001", "S010", "S005", "S011")
SEEDS = (42, 43, 44, 45, 46)
BOOTSTRAP_SEED = 20261117


class Transcript:
    def __init__(self, console, handle):
        self.console, self.handle = console, handle

    def write(self, text):
        self.console.write(text)
        self.handle.write(text)
        return len(text)

    def flush(self):
        self.console.flush()
        self.handle.flush()


def paired_bootstrap(truth, predictions, draws=1000, seed=BOOTSTRAP_SEED):
    """Resample paired trials; leave two-class BA undefined if a class is absent."""
    truth, predictions = np.asarray(truth), np.asarray(predictions)
    if truth.ndim != 1 or truth.shape != predictions.shape or len(truth) == 0:
        raise ValueError("Expected equally sized, nonempty one-dimensional pairs.")
    if set(np.unique(truth)) != {0, 1} or not np.isin(predictions, [0, 1]).all():
        raise ValueError("Expected binary predictions and both true classes.")
    rng = np.random.default_rng(seed)
    records, summary = [], {}
    groups = [np.flatnonzero(truth == label) for label in (0, 1)]
    for method in ("ordinary", "stratified"):
        scores = []
        for draw in range(draws):
            indices = (rng.integers(0, len(truth), len(truth)) if method == "ordinary" else
                       np.concatenate([rng.choice(group, len(group), replace=True) for group in groups]))
            labels, guessed = truth[indices], predictions[indices]
            counts = np.bincount(labels, minlength=2)
            score = None
            if np.all(counts > 0):
                score = float(np.mean([np.mean(guessed[labels == k] == k) for k in (0, 1)]))
                scores.append(score)
            records.append({"method": method, "draw": draw + 1, "BA": score,
                            "true_0": int(counts[0]), "true_1": int(counts[1]),
                            "sample_indices": indices.tolist()})
        quantiles = np.quantile(scores, [.025, .5, .975], method="linear").tolist() if scores else [None] * 3
        summary[method] = {"draws": draws, "valid_two_class_draws": len(scores),
                           "missing_class_draws": draws - len(scores),
                           "p2_5": quantiles[0], "p50": quantiles[1], "p97_5": quantiles[2]}
    return {"seed": seed, "summary": summary, "draws": records}


def stability_facts(history):
    """Describe uninterrupted epoch-end behavior without a chosen BA threshold."""
    if [row["epoch"] for row in history] != list(range(1, len(history) + 1)):
        raise ValueError("Stability requires every epoch in chronological order.")
    both_predictions = [row["train_pred_0"] > 0 and row["train_pred_1"] > 0 for row in history]
    both_correct = [row["train_recall_0"] > 0 and row["train_recall_1"] > 0 for row in history]

    def sustained_start(flags):
        last_failure = max((index for index, flag in enumerate(flags) if not flag), default=-1)
        return history[last_failure + 1]["epoch"] if last_failure + 1 < len(history) else None

    return {"first_both_predictions_epoch": next((r["epoch"] for r, flag in zip(history, both_predictions) if flag), None),
            "both_predictions_sustained_from": sustained_start(both_predictions),
            "both_classes_correct_sustained_from": sustained_start(both_correct),
            "single_prediction_epochs": [r["epoch"] for r, flag in zip(history, both_predictions) if not flag],
            "zero_recall_either_class_epochs": [r["epoch"] for r, flag in zip(history, both_correct) if not flag],
            "final_recall_0": history[-1]["train_recall_0"],
            "final_recall_1": history[-1]["train_recall_1"], "final_train_BA": history[-1]["train_ba"]}


def initial_state(seed):
    seed_run(seed)
    model = EEGNet()
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def final_predictions(result, data, output_dir):
    checkpoint = torch.load(output_dir / result["checkpoint"], map_location="cpu", weights_only=True)
    model = EEGNet().to("cuda:0")
    model.load_state_dict(checkpoint["last_state"])
    loader = make_loader(data[2], data[3], BATCH_SIZE, shuffle=False)
    details = evaluate_class_details(model, loader, torch.device("cuda:0"))
    if details["ba"] != result["final_val_ba"] or details["prediction_counts"] != result["val_prediction_counts"]:
        raise RuntimeError("Reloaded final checkpoint metrics differ.")
    del model, loader, checkpoint
    gc.collect()
    torch.cuda.empty_cache()
    return details


def persist(report, output_dir):
    (output_dir / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def summarize(report):
    seed_rows, bootstrap_rows, cv_rows, stability_rows = [], [], [], []
    for subject in SUBJECTS:
        runs = report["subjects"][subject]["runs"]
        if len(runs) != len(SEEDS):
            continue
        values = [run["final_val_ba"] for run in runs]
        seed_rows.append({"subject": subject, **{f"seed{run['seed']}": run["final_val_ba"] for run in runs},
                          "mean": float(np.mean(values)), "std_ddof1": float(np.std(values, ddof=1)),
                          "min": min(values), "max": max(values)})
        bootstrap = report["subjects"][subject]["bootstrap"]
        for method, values in bootstrap["summary"].items():
            bootstrap_rows.append({"subject": subject, "model_seed": 42, "method": method, **values})
        if subject == "S011":
            stability_rows = [{"seed": run["seed"], **stability_facts(run["history"])} for run in runs]
    for subject in ("S001", "S011"):
        folds = report["cv"].get(subject, [])
        if len(folds) != 5:
            continue
        scores = [fold["final_val_ba"] for fold in folds]
        run3 = report["subjects"][subject]["runs"][0]["final_val_ba"]
        seed_mean = next(row["mean"] for row in seed_rows if row["subject"] == subject)
        old = report["previous_cv20"][subject]
        cv_rows.append({"subject": subject, **{f"fold{i}": value for i, value in enumerate(scores, 1)},
                        "CV_mean100": float(np.mean(scores)), "CV_mean20_previous": old,
                        "Run3_100_seed42": run3, "Run3_100_five_seed_mean": seed_mean,
                        "CV100_minus_Run3_seed42": float(np.mean(scores) - run3),
                        "CV100_minus_Run3_seed_mean": float(np.mean(scores) - seed_mean)})
    report.update(seed_summary=seed_rows, bootstrap_summary=bootstrap_rows,
                  cv_comparison=cv_rows, s011_stability=stability_rows)


def print_results(report):
    for title, key in (("RUN3 BA, SEEDS 42/43/44/45/46; SAMPLE STD ddof=1", "seed_summary"),
                       ("FIXED SEED42 MODEL: PAIRED RUN3 BOOTSTRAP (1000 DRAWS PER METHOD)", "bootstrap_summary"),
                       ("EQUAL BUDGET: 100 EPOCHS PER CV FOLD AND RUN3 MODEL", "cv_comparison")):
        print("\n" + title, flush=True)
        print(pd.DataFrame(report[key]).to_string(index=False, float_format=lambda x: f"{x:.8f}"), flush=True)
    print("\nS011 SEED42 FULL EPOCH-END TRAIN CURVE: recalls use true class denominators", flush=True)
    print(pd.DataFrame(report["subjects"]["S011"]["runs"][0]["history"]).to_string(index=False), flush=True)
    print("\nS011 STABILITY: minimal criterion is recall_0>0 and recall_1>0 at every remaining epoch; no BA threshold", flush=True)
    print(json.dumps(report["s011_stability"], indent=2), flush=True)
    print("ALL LOSSES FINITE:", report["all_losses_finite"], flush=True)
    print("PROTECTED SOURCE FILES:", report["protected_files_unchanged"], flush=True)


def make_plots(report, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for index, subject in enumerate(SUBJECTS):
        row = report["seed_summary"][index]
        values = [row[f"seed{seed}"] for seed in SEEDS]
        axes[0].scatter(np.linspace(index - .15, index + .15, 5), values, color="#236D9C")
        axes[0].errorbar(index, row["mean"], yerr=row["std_ddof1"], fmt="s", color="#D66E2A", capsize=5)
        ordinary = next(r for r in report["bootstrap_summary"] if r["subject"] == subject and r["method"] == "ordinary")
        stratified = next(r for r in report["bootstrap_summary"] if r["subject"] == subject and r["method"] == "stratified")
        for offset, row, color in ((-.1, ordinary, "#236D9C"), (.1, stratified, "#008577")):
            axes[1].vlines(index + offset, row["p2_5"], row["p97_5"], color=color, linewidth=3)
            axes[1].scatter(index + offset, row["p50"], color=color)
    axes[0].set_title("Final Run3 BA: 5 seeds; mean +/- sample SD")
    axes[1].set_title("Seed42 bootstrap: median and 2.5 / 97.5 percentiles")
    axes[1].plot([], [], color="#236D9C", label="Ordinary: two-class draws only")
    axes[1].plot([], [], color="#008577", label="Stratified: observed class counts fixed")
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.set(xticks=range(4), xticklabels=SUBJECTS, ylim=(-.05, 1.15), ylabel="Balanced accuracy")
        ax.grid(axis="y", alpha=.2)
    fig.savefig(output_dir / "run3_uncertainty.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), layout="constrained", sharex=True)
    for run in report["subjects"]["S011"]["runs"]:
        history = run["history"]
        x = [r["epoch"] for r in history]
        for ax, key in zip(axes, ("train_loss", "train_ba", "val_ba")):
            ax.plot(x, [r[key] for r in history], label=f"Seed {run['seed']}", alpha=.85)
    for ax, label in zip(axes, ("Training loss", "Train BA (eval)", "Run3 BA")):
        ax.set_ylabel(label)
        ax.grid(alpha=.2)
    axes[0].legend(ncol=5)
    axes[0].set_title("S011: complete epoch-end measurements for all five seeds")
    axes[-1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.05)
    axes[2].set_ylim(0, 1.05)
    fig.savefig(output_dir / "s011_all_seed_curves.png", dpi=160)
    plt.close(fig)


def write_outputs(report, output_dir):
    for key, filename in (("seed_summary", "seed_summary.csv"), ("bootstrap_summary", "bootstrap_summary.csv"),
                          ("cv_comparison", "cv_comparison.csv"), ("s011_stability", "s011_stability.csv")):
        write_table(output_dir / filename, report[key])
    curve = [{"seed": run["seed"], **row} for run in report["subjects"]["S011"]["runs"] for row in run["history"]]
    write_table(output_dir / "s011_all_epochs.csv", curve)
    predictions, bootstrap_draws, folds = [], [], []
    for subject, entry in report["subjects"].items():
        for run in entry["runs"]:
            details = run["run3_details"]
            predictions.extend({"subject": subject, "seed": run["seed"], "trial_index": i,
                                "truth": truth, "prediction": prediction}
                               for i, (truth, prediction) in enumerate(zip(details["truth"], details["predictions"])))
        bootstrap_draws.extend({"subject": subject, **row} for row in entry["bootstrap"]["draws"])
    for subject, results in report["cv"].items():
        folds.extend({"subject": subject, "fold": row["fold"], "train_n": row["train_n"], "val_n": row["val_n"],
                      "BA": row["final_val_ba"], "pred_0": row["val_prediction_counts"][0],
                      "pred_1": row["val_prediction_counts"][1]} for row in results)
    write_table(output_dir / "run3_predictions.csv", predictions)
    write_table(output_dir / "bootstrap_draws.csv", bootstrap_draws)
    write_table(output_dir / "cv_folds.csv", folds)
    lines = ["# Run3 评估波动与统一训练预算实验", "", "## 实验口径", "",
             "四个被试分别使用种子 42、43、44、45、46，从头训练 100 epoch。种子控制初始化、批次顺序和 dropout。"
             "表中 BA 均来自第 100 epoch 的最终权重；标准差为样本标准差（ddof=1）。不按 Run3 最佳 epoch 挑选成绩。", "",
             "模型、预处理、Adam（lr=0.001、weight_decay=0）、batch size=16、无权重交叉熵均沿用此前配置。"
             "无 scheduler、无早停、无 AMP；固定完整训练预算，同时保存最佳与最终权重。训练集指标在 eval 模式计算，"
             "保留模型状态和随机数状态，不参与梯度更新。", "",
             "Bootstrap 固定 seed42 的最终模型，在每个被试 10 个 Run3 trial 的 (真实标签, 预测) 配对上有放回抽取 10 对，重复 1000 次。"
             "普通重采样中，若抽样只包含一个真实类别，固定两类的 BA 无定义，记录为空并单列数量；普通分位数仅使用两类都存在的抽样。"
             "补充分层 bootstrap 各 1000 次，固定原始类别数量，使每次两类均存在。分位数使用线性插值。"
             "这些百分位区间以当前 10 个 trial 和固定模型为条件，不能覆盖所有未来 Run 的分布变化。", "",
             "CV 沿用 KFold(5, shuffle=True, random_state=42)，仅对 Run1+2 分折，Run3 不参与。"
             "每折从 seed42 的同一初始化训练 100 epoch，80 trial 训练、20 trial 留出；Run3 模型使用 100 trial 训练、10 trial 评估。"
             "本次按用户明确要求做随机 trial CV。统一 epoch 数后，训练样本量、评估样本量与数据来源仍有差异。", "",
             "## 五种子最终 Run3 BA", "", "|被试|42|43|44|45|46|均值|样本标准差|min|max|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["seed_summary"]:
        lines.append("|" + row["subject"] + "|" + "|".join(f"{row[key]:.6f}" for key in
                     [f"seed{seed}" for seed in SEEDS] + ["mean", "std_ddof1", "min", "max"]) + "|")
    lines += ["", "## Run3 10-trial bootstrap", "", "|被试|方法|有效次数|缺类别次数|2.5%|50%|97.5%|",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in report["bootstrap_summary"]:
        lines.append(f"|{row['subject']}|{row['method']}|{row['valid_two_class_draws']}|{row['missing_class_draws']}|"
                     f"{row['p2_5']:.6f}|{row['p50']:.6f}|{row['p97_5']:.6f}|")
    lines += ["", "![五种子和 bootstrap](run3_uncertainty.png)", "", "## 统一为 100 epoch 的 CV 与 Run3", "",
              "|被试|5 折 BA|CV 均值|此前 CV20 均值|Run3 seed42|Run3 五种子均值|CV−Run3 seed42|CV−Run3 种子均值|",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for row in report["cv_comparison"]:
        scores = ", ".join(f"{row[f'fold{i}']:.6f}" for i in range(1, 6))
        lines.append(f"|{row['subject']}|{scores}|" + "|".join(f"{row[key]:.6f}" for key in
                     ("CV_mean100", "CV_mean20_previous", "Run3_100_seed42", "Run3_100_five_seed_mean",
                      "CV100_minus_Run3_seed42", "CV100_minus_Run3_seed_mean")) + "|")
    lines += ["", "## S011 完整曲线与持续行为", "",
              "下表使用 seed42，全部五个种子的 500 个 epoch 记录见 [完整曲线 CSV](s011_all_epochs.csv)。"
              "‘持续输出两类’指从该 epoch 到第 100 epoch 每次训练集评估均输出两类；"
              "‘持续正确识别两类’采用最小可观测口径：此后每次评估两类召回率均大于零。"
              "这两个口径不等同于达到预定性能或统计显著性。", "",
              "|种子|首次输出两类|持续输出两类起点|持续正确识别两类起点|最终 recall0|最终 recall1|最终 train BA|",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["s011_stability"]:
        lines.append(f"|{row['seed']}|{row['first_both_predictions_epoch']}|{row['both_predictions_sustained_from']}|"
                     f"{row['both_classes_correct_sustained_from']}|{row['final_recall_0']:.6f}|{row['final_recall_1']:.6f}|{row['final_train_BA']:.6f}|")
    lines += ["", "![S011 五种子完整曲线](s011_all_seed_curves.png)", "",
              "|Epoch|Train loss|Train BA|Train pred 0/1|Recall0|Recall1|Run3 BA|", "|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["subjects"]["S011"]["runs"][0]["history"]:
        lines.append(f"|{row['epoch']}|{row['train_loss']:.8f}|{row['train_ba']:.6f}|{row['train_pred_0']}/{row['train_pred_1']}|"
                     f"{row['train_recall_0']:.6f}|{row['train_recall_1']:.6f}|{row['val_ba']:.6f}|")
    lines += ["", "## 执行核验", "", "```json", json.dumps({key: report[key] for key in
              ("all_losses_finite", "completed_runs", "protected_files_unchanged", "seed42_previous_comparison", "elapsed_seconds")}, indent=2),
              "```", "", "[配置与逐 epoch 结果](results.json) · [控制台完整输出](console.log) · "
              "[逐 trial 预测](run3_predictions.csv) · [bootstrap 每次抽样](bootstrap_draws.csv) · [CV 分折结果](cv_folds.csv)", "",
              "[实验脚本](../../run_run3_uncertainty.py) · [上一轮 17 被试报告](../all_subjects_100epochs_cv/report.md)"]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(output_dir):
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.cuda.reset_peak_memory_stats()
    protected = [ROOT / name for name in ("data_utils.py", "preprocess.py", "model.py")]
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    previous = json.loads((ROOT / "reports/all_subjects_100epochs_cv/results.json").read_text(encoding="utf-8"))
    base = EEGNet()
    optimizer = torch.optim.Adam(base.parameters(), lr=LEARNING_RATE)
    configuration = {"optimizer": "Adam", "optimizer_defaults": optimizer.defaults,
                     "batch_size": BATCH_SIZE, "loss": "CrossEntropyLoss", "class_weights": None,
                     "scheduler": None, "seeds": SEEDS, "epochs": 100, "cv_epochs_per_fold": 100,
                     "cv_split_seed": 42, "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_draws_per_method": 1000,
                     "model": {key: getattr(base, key) for key in
                       ("time_points", "num_classes", "F1", "D", "F2", "kernel_length", "dropout")},
                     "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                     "cpu_threads": torch.get_num_threads(), "early_stopping": False, "AMP": False}
    if json.loads(json.dumps(optimizer.defaults)) != previous["configuration"]["optimizer_defaults"]:
        raise RuntimeError("Optimizer defaults changed from the previous experiment.")
    report = {"configuration": configuration, "subjects": {}, "cv": {}, "seed42_previous_comparison": {},
              "previous_cv20": {subject: float(np.mean([fold["final_val_ba"] for fold in previous["subjects"][subject]["cv_folds"]]))
                                for subject in ("S001", "S011")}, "protected_source_sha256_before": hashes}
    print("UNCHANGED CONFIGURATION:\n" + json.dumps(configuration, indent=2), flush=True)
    cache = {}
    for subject in SUBJECTS:
        data = load_data(subject, output_dir)
        cache[subject] = data
        if len(data[3]) != 10:
            raise ValueError(f"{subject}: expected 10 Run3 trials, found {len(data[3])}.")
        report["subjects"][subject] = {"runs": []}
        for seed in SEEDS:
            print(f"\nREPEATED TRAINING {subject}, SEED {seed}, FULL 100 EPOCHS", flush=True)
            result = train_diagnostic(subject, data, 100, f"seed{seed}_100epochs", initial_state(seed), output_dir,
                                      train_eval_every=1 if subject == "S011" else 20,
                                      print_every=20, seed=seed, record_train_recalls=subject == "S011")
            result["run3_details"] = final_predictions(result, data, output_dir)
            report["subjects"][subject]["runs"].append(result)
            print(f"FINAL {subject} seed={seed}: Run3_BA={result['final_val_ba']:.8f}, "
                  f"pred={result['val_prediction_counts']}, train_BA={result['final_train_ba']:.8f}", flush=True)
            if seed == 42:
                old = previous["subjects"][subject]["run100"]
                losses = np.array([row["train_loss"] for row in result["history"]])
                old_losses = np.array([row["train_loss"] for row in old["history"]])
                report["seed42_previous_comparison"][subject] = {
                    "loss_curves_bitwise_equal": bool(np.array_equal(losses, old_losses)),
                    "max_abs_loss_difference": float(np.max(np.abs(losses - old_losses))),
                    "final_Run3_BA_equal": result["final_val_ba"] == old["final_val_ba"],
                    "initial_state_equal": result["initial_state_sha256"] == old["initial_state_sha256"],
                    "batch_orders_equal": result["batch_orders_sha256"] == old["batch_orders_sha256"]}
                print("SEED42 REPRODUCTION:", report["seed42_previous_comparison"][subject], flush=True)
            persist(report, output_dir)
        details = report["subjects"][subject]["runs"][0]["run3_details"]
        report["subjects"][subject]["bootstrap"] = paired_bootstrap(details["truth"], details["predictions"])
        print(f"{subject} BOOTSTRAP:", report["subjects"][subject]["bootstrap"]["summary"], flush=True)
        persist(report, output_dir)
    for subject in ("S001", "S011"):
        X, y, _, _ = cache[subject]
        report["cv"][subject] = []
        for fold, (train_indices, val_indices) in enumerate(cv_folds(len(y)), 1):
            print(f"\n{subject} CV FOLD {fold}/5, 100 EPOCHS, SEED42: "
                  f"train={len(train_indices)}, heldout={len(val_indices)}, Run3 excluded", flush=True)
            data = X[train_indices], y[train_indices], X[val_indices], y[val_indices]
            result = train_diagnostic(subject, data, 100, f"cv100_fold{fold}", initial_state(42), output_dir)
            result.update(fold=fold, train_indices=train_indices.tolist(), val_indices=val_indices.tolist())
            report["cv"][subject].append(result)
            persist(report, output_dir)
    summarize(report)
    all_runs = [run for entry in report["subjects"].values() for run in entry["runs"]] + [run for folds in report["cv"].values() for run in folds]
    report["completed_runs"] = {"seeded_100epochs": sum(len(entry["runs"]) for entry in report["subjects"].values()),
                                "CV_100epochs": sum(len(folds) for folds in report["cv"].values())}
    report["all_losses_finite"] = all(run["all_finite"] for run in all_runs)
    report["protected_files_unchanged"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name] for path in protected}
    report["peak_GPU_allocated_MiB"] = torch.cuda.max_memory_allocated() / 1024 ** 2
    report["elapsed_seconds"] = time.perf_counter() - started
    if report["completed_runs"] != {"seeded_100epochs": 20, "CV_100epochs": 10} or not report["all_losses_finite"] or not all(report["protected_files_unchanged"].values()):
        raise RuntimeError("Completion invariant failed; inspect results.json.")
    persist(report, output_dir)
    print_results(report)
    make_plots(report, output_dir)
    write_outputs(report, output_dir)
    print(f"\nREPORT: {output_dir / 'report.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/run3_uncertainty_equal_budget")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "loading.log").write_text("", encoding="utf-8")
    console = sys.stdout
    with (args.output_dir / "console.log").open("w", encoding="utf-8") as transcript:
        sys.stdout = Transcript(console, transcript)
        try:
            return run(args.output_dir.resolve())
        finally:
            sys.stdout = console


if __name__ == "__main__":
    raise SystemExit(main())
