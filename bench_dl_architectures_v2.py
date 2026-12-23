"""Corrected V6, EEGNet versus EEGConformer, with a CV-only decision rule.

Reuse the verified training engine with explicit process-local configuration.
Historical experiment defaults/reports remain intact. Workers never load Run3;
finalization freezes the CV verdict first, then scores each Run3 exactly once.
"""

import argparse
import contextlib
from dataclasses import asdict
import hashlib
import json
import sys
import time
import uuid

import numpy as np
import pandas as pd
import torch

import bench_dl_architectures as engine
from bench_dl_input import array_hash, dataset, score
from data_utils import load_run
from diagnose_training import cv_folds
from evaluate import ROOT, _prepare_runtime, _save_json
from preprocess_v2 import InputVariant, extract_cue_windows, preprocess_variant
from run_cross_run_validation import markdown_table
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects


OUTPUT = ROOT / "reports/dl_architectures_v2"
RUNS = OUTPUT / "architecture_runs"
INPUT = InputVariant(2., car=True, forward=True, initial_state="steady")
NAMES = ("EEGNet", "EEGConformer")
VERSION = "dl_architectures_v2_fixed_V6_steady_seed42_wd001_CV_only"
AUDIT = ROOT / "reports/v6_input_audit/reruns/input_confirmation"
PROTECTED = (*engine.PROTECTED, "model_conformer.py", "bench_dl_architectures.py")


def verdict(cv_mean):
    if cv_mean >= .75:
        return "保留 EEGConformer，进入多种子集成。"
    if cv_mean > .72:
        return "保留 EEGConformer，但先做 seed 43/44 复核，确认不是单种子波动。"
    return "放弃本轮换架构，转“跨被试自监督预训练 + EEGNet 微调”。"


def configure_engine():
    engine.OUTPUT = OUTPUT
    engine.VERSION = VERSION
    engine.INPUTS = {"V6": INPUT}
    engine.ARCHITECTURES = NAMES
    original_config = engine.phase_config
    original_load = engine.load_training

    def configuration(phase):
        if phase != "architectures":
            raise ValueError("This experiment has only the architecture phase.")
        result = original_config(phase)
        result.pop("abandon_new_architectures_if_both_at_most")
        result["architecture_specifications"].pop("ATCNet")
        result["new_model_source_sha256"].pop("model_atcnet.py")
        result.update(input_gate="historical fixed V6 CV mean >= historical V2 CV mean only",
                      Run3_used_for_selection=False, Run3_reporting="once, after all CV is frozen",
                      filter_state="independent per-trial/channel sosfilt_zi(sos) * first sample",
                      conformer_keep_at_least=.75, conformer_seed_recheck_above=.72,
                      conformer_abandon_at_most=.72)
        return result

    def verified_load(subject):
        short, raw, y, provenance = original_load(subject)
        old = json.loads((AUDIT / f"{subject}_V6.json").read_text(encoding="utf-8"))
        actual = preprocess_variant(raw, INPUT)
        assert asdict(INPUT) == old["fingerprint"]["config"]["inputs"]["V6"]
        assert array_hash(actual) == old["fingerprint"]["X"]
        assert array_hash(y) == old["fingerprint"]["y"]
        print(f"VERIFIED FIXED V6 {subject}: input/label SHA256 exactly match corrected audit; "
              f"shape={actual.shape}; no old weights reused.", flush=True)
        return short, raw, y, provenance

    engine.phase_config = configuration
    engine.load_training = verified_load


def initialize():
    """Freeze the corrected CV-only protocol before pilot or worker training."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    fixed = pd.read_csv(AUDIT / "summary.csv", usecols=["name", "cv_mean"]).set_index("name")
    baseline = pd.read_csv(ROOT / "reports/dl_input_ablation/ablation.csv", usecols=["variant", "cv_accuracy"])
    v6, v2 = float(fixed.loc["V6", "cv_mean"]), float(baseline.query("variant=='V2'").cv_accuracy.mean())
    if v6 < v2 - 1e-12:
        raise RuntimeError("Corrected V6 did not pass the CV-only input gate.")
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in PROTECTED}
    configuration = {"protocol": engine.phase_config("architectures"), "protected_sha256": hashes,
                     "input_gate": {"metric": "CV accuracy mean", "V6": v6, "V2": v2, "passed": True,
                                    "Run3_used": False}}
    path = RUNS / "configuration.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == configuration
    else:
        staging = path.with_name("configuration_" + uuid.uuid4().hex + ".json")
        _save_json(staging, configuration)
        staging.replace(path)
    print("CV-ONLY FROZEN CONFIG", configuration, flush=True)
    return hashes


def entries_complete():
    entries = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(RUNS.glob("S*.json"))]
    subjects = discover_subjects(ROOT / "Training set")
    assert {(entry["subject"], entry["label"]) for entry in entries} == {(s, a) for s in subjects for a in NAMES}
    assert all(e.get("complete") and len(e["folds"]) == 5 and e["source"] is not None for e in entries)
    return entries


def freeze_cv(entries):
    cv = pd.DataFrame([{"subject": e["subject"], "architecture": e["label"], "cv_accuracy": e["cv_accuracy"]}
                       for e in entries])
    summary = cv.groupby("architecture").cv_accuracy.agg(["median", "mean"])
    decision = verdict(float(summary.loc["EEGConformer", "mean"]))
    record = {"CV": cv.to_dict("records"), "summary": summary.reset_index().to_dict("records"),
              "verdict": decision, "decision_uses": "EEGConformer CV accuracy mean only",
              "Run3_used_for_selection": False, "config": engine.phase_config("architectures")}
    path = RUNS / "CV_frozen_before_Run3.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == record
    else:
        _save_json(path, record)
    print("CV FROZEN BEFORE RUN3\n" + summary.to_string(), flush=True)
    print("CV-ONLY VERDICT:", decision, flush=True)
    return record


def summarize(entries):
    rows = []
    for entry in entries:
        metrics = entry["run3_metrics"]
        rows.append({"subject": entry["subject"], "architecture": entry["label"], "cv_accuracy": entry["cv_accuracy"],
                     "run3_accuracy": metrics["accuracy"], "run3_ba": metrics["ba"],
                     "parameter_count": entry["source"]["parameter_count"], "weight_decay": .01,
                     **{f"fold{i}_accuracy": fold["final_metrics"]["accuracy"] for i, fold in enumerate(entry["folds"], 1)}})
    per_subject = pd.DataFrame(rows)
    per_subject.to_csv(OUTPUT / "per_subject.csv", index=False, encoding="utf-8-sig")
    comparison = per_subject.groupby("architecture").agg(cv_median=("cv_accuracy", "median"), cv_mean=("cv_accuracy", "mean"),
                 run3_accuracy_mean=("run3_accuracy", "mean"), parameter_count=("parameter_count", "first")).reindex(NAMES)
    for name in NAMES:
        reference = next(e["folds"][0] for e in entries if e["subject"] == "S001" and e["label"] == name)
        assert reference["serial_S001_cv1_timing"]
        comparison.loc[name, "serial_S001_cv1_seconds"] = reference["seconds"]
        folds = [r["seconds"] for e in entries if e["label"] == name for r in e["folds"]]
        comparison.loc[name, "all_folds_median_seconds"] = float(np.median(folds))
    comparison.to_csv(OUTPUT / "architecture_compare.csv", encoding="utf-8-sig")
    print("FINAL ARCHITECTURE COMPARISON\n" + comparison.to_string(), flush=True)
    return comparison, per_subject


def finalize():
    entries = entries_complete()
    frozen = freeze_cv(entries)
    for subject in discover_subjects(ROOT / "Training set"):
        pending = [e for e in entries if e["subject"] == subject and "run3_metrics" not in e]
        if not pending:
            continue
        df, cols = load_run(ROOT / "Training set" / f"{subject}-003_eeg.csv")
        raw, y, _ = extract_cue_windows(df, cols, 2.)
        X = preprocess_variant(raw, INPUT)
        print(f"FINAL REPORT ONLY {subject} Run3: {X.shape}, labels={np.bincount(y,minlength=2).tolist()}, "
              f"finite={np.isfinite(X).all()}", flush=True)
        for entry in pending:
            saved = torch.load(OUTPUT / entry["source"]["checkpoint"], map_location="cpu", weights_only=True)
            model = engine.make_model(entry["label"]).cuda()
            model.load_state_dict(saved["last_state"], strict=True)
            entry["run3_metrics"] = score(model, dataset(X, y))
            _save_json(RUNS / f"{subject}_{entry['label']}.json", entry)
            print(f"FINAL {subject} {entry['label']}: CV={entry['cv_accuracy']:.6f}, "
                  f"Run3 accuracy={entry['run3_metrics']['accuracy']:.6f}", flush=True)
            del model
    comparison, per_subject = summarize(entries)
    runs = [r for e in entries for r in [*e["folds"], e["source"]]]
    assert len(runs) == 204
    assert all(len(r["history"]) == 100 and np.isfinite([h["train_loss"] for h in r["history"]]).all() for r in runs)
    elapsed = time.time() - (RUNS / "configuration.json").stat().st_mtime
    marker = {"complete": True, "model_runs": 204, "CV_runs": 170, "full_Run1plus2_source_runs": 34,
              "finite_epoch_losses": 20400, "ATCNet_runs": 0, "wall_seconds_from_configuration": elapsed,
              "CV_only_verdict": frozen["verdict"], "Run3_used_for_selection": False}
    if not (RUNS / "complete.json").exists():
        _save_json(RUNS / "complete.json", marker)
    write_report(comparison, per_subject, frozen)


def write_report(comparison, per_subject, frozen):
    budget = json.loads((RUNS / "complete.json").read_text(encoding="utf-8"))
    wide = per_subject.pivot(index="subject", columns="architecture", values=["cv_accuracy", "run3_accuracy"])
    wide.columns = [f"{architecture}_{metric}" for metric, architecture in wide.columns]
    lines = ["# 修复版 V6：EEGNet 与 EEGConformer 公平对比", "", frozen["verdict"], "",
             "## 主要结果", "", markdown_table(comparison.reset_index()), "",
             "CV为每被试5个最终epoch accuracy的算术平均，再对17被试计算median/mean；Run3为17被试最终源模型accuracy的均值。"
             "BA在逐被试结果中附报，不用于架构判据。", "",
             "serial_S001_cv1_seconds：独占GPU条件下S001第一折的完整100epoch，包含逐epoch CV评估；"
             "两架构相同80训练/20验证，串行计时。该折随后纳入全量结果，没有额外训练或复用旧实验权重。"
             "all_folds_median_seconds包含并行调度影响，仅作实际作业耗时记录。", "",
             "## V6相对坏输入的改变", "",
             "固定窗口为cue前2秒到cue后5秒，8通道、1750点；CAR → 8–30Hz前向6阶Butterworth → "
             "float32 → 逐trial逐通道z-score；没有陷波、没有多项式去趋势。", "",
             "坏输入以全零滤波状态启动。CAR后仍有各通道不同的巨大直流偏置，这些偏置产生强启动振铃，"
             "随后主导z-score、压缩真正的cue阶段信号。修复版对每个trial、每个通道独立使用"
             "`zi = sosfilt_zi(sos) * x[0]`，不共享状态、不读取窗外或其他trial。"
             "窗口锚点仍是标签行前500点，其他预处理和模型保持一致。", "",
             "此前审计中，S001同一trial未标准化峰值从7207.50降到12.13；标准化后的cue阶段RMS从0.00808恢复到0.95655。"
             "修复版V6（wd=0）的CV mean为0.711961，坏输入V6为0.523333。"
             "本轮统一wd=0.01，两架构都从头重训，不拿这些旧数字作为公平对比结果。", "",
             "## 为什么本轮不再用Run3做门槛", "",
             "本轮预先固定以CV为唯一门槛：修复版V6历史CV mean=0.711961 ≥ V2的0.707059，允许进入架构比较。"
             "Run3每被试只有10个trial，上一轮1.76个百分点差异按本轮约定不构成否决理由；"
             "不再要求Run3不下降。模型/输入、超参数、epoch和后续判据均不依据Run3调整。", "",
             "全部CV与完整Run1+2源模型训练完成后，先保存仅含CV的架构结论，再统一记录一次Run3。"
             "因此本轮无论Run3升降，均不改变CV判据结论。", "",
             "## 训练与公平性", "",
             "Adam lr=1e-3、weight_decay=1e-2、batch16、交叉熵、seed42、100epoch、无早停、最终epoch权重；"
             "无scheduler/AMP/class weight/配额校正。沿用原先5折trial随机划分（KFold shuffle=True, random_state=42），"
             "仅在本被试Run1+2内划分，两架构逐被试输入/标签、折分、样本顺序相同。"
             "此处按用户本轮明确指定的既有5折协议执行。", "",
             "EEGNet保持TimePool版本：T=1750时adaptive_avg_pool到39，分类头624维，总参数2482。"
             "EEGConformer保持原紧凑实现：patch时间卷积(1,25)/stride(1,15)，d_model40、nhead5、ff80、"
             "2层TransformerEncoder、dropout0.3，116 tokens，flatten线性头，总参数49642。"
             "两者沿用相同空间卷积max-norm=1、分类头max-norm=0.25。未改变网络结构。ATCNet完全不运行。", "",
             "每个源模型用该被试自己的Run1+2全量训练。S006使用75条，S007因缺Run2使用50条，"
             "其余被试100条；不补数据。Run3各10条，不参与CV。", "",
             "## 预先固定的判据", "",
             "只读取EEGConformer的17被试CV accuracy mean：≥0.75保留并进入多种子集成；"
             "0.72<mean<0.75保留但先用seed43/44复核；≤0.72放弃本轮换架构，"
             "转跨被试自监督预训练与EEGNet微调。边界0.72归入用户指定的≤0.72分支。"
             "本轮执行seed42，后续阶段未在本轮自动展开。", "", "**" + frozen["verdict"] + "**", "",
             "## 逐被试结果", "", markdown_table(wide.reset_index()), "",
             "## 运行完整性", "",
             f"17被试×2架构×(5折CV+1个全量源模型)={budget['model_runs']}次训练，"
             f"全部100epoch；{budget['finite_epoch_losses']}个epoch loss全部有限。"
             f"从冻结配置至最后汇总墙钟时间{budget['wall_seconds_from_configuration']:.3f}秒。"
             "训练过程中逐batch检查logits、loss、梯度、更新后的参数和BN状态为有限值。", ""]
    path = OUTPUT / "verification.json"
    if path.exists():
        check = json.loads(path.read_text(encoding="utf-8"))
        lines.extend([f"另已独立读取{check['unique_checkpoints']}个保存检查点：参数量/100epoch/seed42/wd0.01/"
                      "所有参数及BN状态有限；输入/标签哈希与修复审计一致，两架构折分相同；"
                      "核心源码哈希保持不变。核对过程没有再次评分Run3。", ""])
    lines.extend(["[架构汇总](./architecture_compare.csv) · [逐被试和逐折](./per_subject.csv) · "
                  "[控制台](./console.log) · [检查点](./checkpoints/) · "
                  "[CV结论冻结记录](./architecture_runs/CV_frozen_before_Run3.json)", ""])
    (OUTPUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def verify():
    """Audit saved outputs/provenance without retraining or rescoring Run3."""
    entries = entries_complete()
    hashes = json.loads((RUNS / "configuration.json").read_text(encoding="utf-8"))["protected_sha256"]
    assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest for name, digest in hashes.items())
    paths, loss_count = set(), 0
    for subject in discover_subjects(ROOT / "Training set"):
        paired = [e for e in entries if e["subject"] == subject]
        old = json.loads((AUDIT / f"{subject}_V6.json").read_text(encoding="utf-8"))
        for entry in paired:
            assert entry["fingerprint"]["X"] == old["fingerprint"]["X"]
            assert entry["fingerprint"]["y"] == old["fingerprint"]["y"]
            assert entry["fingerprint"]["config"] == engine.phase_config("architectures")
            n = entry["source"]["train_n"]
            assert n == (75 if subject == "S006" else 50 if subject == "S007" else 100)
            for fold, (train, val) in zip(entry["folds"], cv_folds(n), strict=True):
                assert fold["train_indices"] == train.tolist() and fold["val_indices"] == val.tolist()
                assert len(set(fold["final_metrics"]["truth"])) == 2
            for run in [*entry["folds"], entry["source"]]:
                assert run["epochs"] == 100 and run["seed"] == 42 and run["weight_decay"] == .01
                assert [h["epoch"] for h in run["history"]] == list(range(1, 101))
                assert np.isfinite([h["train_loss"] for h in run["history"]]).all()
                path = OUTPUT / run["checkpoint"]
                assert path not in paths
                paths.add(path)
                saved = torch.load(path, map_location="cpu", weights_only=True)
                assert saved["version"] == VERSION and saved["seed"] == 42 and saved["weight_decay"] == .01
                assert saved["epochs"] == 100 and saved["architecture"] == entry["label"]
                assert all(bool(torch.isfinite(value).all()) for value in saved["last_state"].values())
                count = sum(value.numel() for key, value in saved["last_state"].items()
                            if not key.endswith(("running_mean", "running_var", "num_batches_tracked")))
                assert count == saved["parameter_count"] == (2482 if entry["label"] == "EEGNet" else 49642)
                loss_count += len(run["history"])
            assert len(entry["run3_metrics"]["truth"]) == 10
        assert paired[0]["fingerprint"]["X"] == paired[1]["fingerprint"]["X"]
        assert paired[0]["fingerprint"]["y"] == paired[1]["fingerprint"]["y"]
    assert len(paths) == 204 and loss_count == 20400
    frozen = json.loads((RUNS / "CV_frozen_before_Run3.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(OUTPUT / "architecture_compare.csv").set_index("architecture")
    assert frozen["verdict"] == verdict(float(summary.loc["EEGConformer", "cv_mean"]))
    result = {"unique_checkpoints": len(paths), "finite_epoch_losses": loss_count, "subjects": 17,
              "model_and_preprocessing_sources_unchanged": True, "all_saved_states_finite": True,
              "input_and_label_hashes_match_corrected_audit": True, "same_original_folds_for_both_models": True,
              "every_CV_validation_contains_both_classes": True, "Run3_used_for_selection": False,
              "Run3_rescored_during_verification": False, "ATCNet_runs": 0}
    _save_json(OUTPUT / "verification.json", result)
    print("VERIFICATION", result, flush=True)
    per_subject = pd.read_csv(OUTPUT / "per_subject.csv")
    write_report(summary, per_subject, frozen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--initialize-only", action="store_true")
    parser.add_argument("--finalize-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    configure_engine()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "console.log").open("a", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)), contextlib.redirect_stderr(Transcript(sys.stderr, handle)):
            _prepare_runtime()
            hashes = initialize()
            print("RUNTIME", {"python": sys.executable, "torch": torch.__version__, "GPU": torch.cuda.get_device_name(0)}, flush=True)
            if args.initialize_only:
                return
            if args.verify_only:
                verify()
            elif args.finalize_only:
                finalize()
            else:
                for subject in (["S001"] if args.pilot else args.subjects or discover_subjects(ROOT / "Training set")):
                    engine.run_subject("architectures", subject, pilot=args.pilot)
                print("WORKER DONE: no Run3 file loaded.", flush=True)
            assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest for name, digest in hashes.items())


if __name__ == "__main__":
    main()
