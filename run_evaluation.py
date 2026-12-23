"""Run reusable Run3 and equal-budget CV evaluation for every actual subject."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

from evaluate import (DEFAULT_SEEDS, ROOT, evaluate_all_subjects, evaluate_cv,
                      protocol_config)
from test_load_all_subjects import discover_subjects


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


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def reference_checks(output_dir, subjects, seeds, epochs):
    """Compare newly trained overlapping runs with existing measurements."""
    if epochs != 100:
        return []
    references = {}
    previous = ROOT / "reports/all_subjects_100epochs_cv/results.json"
    if previous.is_file():
        for subject, entry in json.loads(previous.read_text(encoding="utf-8"))["subjects"].items():
            references[(subject, "run3", 42)] = entry["run100"]
    previous = ROOT / "reports/run3_uncertainty_equal_budget/results.json"
    if previous.is_file():
        previous = json.loads(previous.read_text(encoding="utf-8"))
        for subject, entry in previous["subjects"].items():
            for run in entry["runs"]:
                references[(subject, "run3", run["seed"])] = run
        for subject, folds in previous["cv"].items():
            for fold in folds:
                references[(subject, "cv", fold["fold"])] = fold
    checks = []
    for subject in subjects:
        for split, filename, key in (("run3", "run3", "runs"), ("cv", "cv", "folds")):
            current = json.loads((output_dir / f"{subject}_{filename}.json").read_text(encoding="utf-8"))
            if split == "cv" and current["n_folds"] != 5:
                continue
            for run in current[key]:
                identity = run["seed"] if split == "run3" else run["fold"]
                reference = references.get((subject, split, identity))
                if reference is None:
                    continue
                losses = np.asarray([row["train_loss"] for row in run["history"]])
                old_losses = np.asarray([row["train_loss"] for row in reference["history"]])
                checks.append({"subject": subject, "split": split, "seed_or_fold": identity,
                               "loss_curves_bitwise_equal": bool(np.array_equal(losses, old_losses)),
                               "loss_max_abs_difference": float(np.max(np.abs(losses - old_losses))),
                               "final_ba_equal": run["final_val_ba"] == reference["final_val_ba"],
                               "initial_state_equal": run["initial_state_sha256"] == reference["initial_state_sha256"],
                               "batch_orders_equal": run["batch_orders_sha256"] == reference["batch_orders_sha256"]})
    return checks


def write_report(output_dir, comparison, configuration, verification):
    lines = ["# 固定评估协议：五种子 Run3 与统一预算 CV", "",
             "每个被试在 Run1+2 上分别用各随机种子从头训练，报告最终 epoch 的 Run3 BA。"
             "CV 仅对 Run1+2 做 KFold(shuffle=True, random_state=42)，每折使用种子 42 从头训练，"
             "Run3 不进入 CV。两种评估均跑满指定 epoch，不启用早停。"
             "标准差为样本标准差（ddof=1）；CV−Run3 使用 Run3 的种子均值。", "",
             "S006 的训练数据为 75 条；S007 缺 Run2，训练数据为 50 条。其余被试为 100 条。"
             "每个被试 Run3 为 10 条，类别数量使用实际数据。", "",
             "```json", json.dumps(configuration, indent=2, ensure_ascii=False), "```", "",
             "|subject|mean_run3_ba|std_run3_ba|cv_mean_ba|cv_minus_run3|",
             "|---|---:|---:|---:|---:|"]
    for row in comparison.to_dict("records"):
        lines.append(f"|{row['subject']}|{row['mean_run3_ba']:.6f}|{row['std_run3_ba']:.6f}|{row['cv_mean_ba']:.6f}|{row['cv_minus_run3']:.6f}|")
    lines += ["", "```json", json.dumps(verification, indent=2, ensure_ascii=False), "```", "",
              "[汇总 CSV](comparison.csv) · [每个种子的 BA 与统计量](run3_seed_summary.csv) · "
              "[每折 CV 指标](cv_folds.csv) · [完整控制台输出](console.log) · [与既有实验核对](reference_checks.csv)", "",
              "每个被试的 *_run3.json、*_cv.json 包含全部 loss、最终/最佳 BA、种子、初始化哈希、"
              "批次顺序哈希和 CV 索引；[checkpoints](checkpoints/) 同时保存最佳与最终权重。", "",
              "## 直接调用", "", "```python", "from evaluate import evaluate_subject, evaluate_all_subjects, evaluate_cv", "",
              "run3 = evaluate_subject('S001')", "print(run3['seed_bas'], run3['mean_ba'], run3['std_ba'])", "",
              "cv = evaluate_cv('S001')", "print(cv['fold_bas'], cv['mean_ba'])", "",
              "frame = evaluate_all_subjects(seeds=[42, 43, 44, 45, 46], epochs=100)", "```", "",
              "[评估模块](../../evaluate.py) · [全部被试运行脚本](../../run_evaluation.py)"]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    started = time.perf_counter()
    output_dir = args.output_dir.resolve()
    protected = [ROOT / filename for filename in ("data_utils.py", "preprocess.py", "model.py")]
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    subjects = discover_subjects(ROOT / "Training set")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    configuration = {**protocol_config(), "seeds": args.seeds, "epochs": args.epochs,
                     "n_folds": args.n_folds, "torch": torch.__version__, "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(0), "subjects": subjects}
    write_json(output_dir / "configuration.json", configuration)
    print("FIXED EVALUATION PROTOCOL\n" + json.dumps(configuration, indent=2), flush=True)
    frame = evaluate_all_subjects(args.seeds, args.epochs, output_dir=output_dir)
    comparisons, fold_rows = [], []
    for number, row in enumerate(frame.to_dict("records"), 1):
        print(f"\nCV SUBJECT {number}/{len(frame)}: {row['subject']}", flush=True)
        cv = evaluate_cv(row["subject"], args.n_folds, args.epochs, output_dir=output_dir)
        comparisons.append({"subject": row["subject"], "mean_run3_ba": row["mean_ba"],
                            "std_run3_ba": row["std_ba"], "cv_mean_ba": cv["mean_ba"],
                            "cv_minus_run3": cv["mean_ba"] - row["mean_ba"]})
        fold_rows.extend({"subject": row["subject"], "fold": fold["fold"], "ba": fold["final_val_ba"],
                          "train_n": fold["train_n"], "heldout_n": fold["val_n"],
                          "pred_0": fold["val_prediction_counts"][0], "pred_1": fold["val_prediction_counts"][1]}
                         for fold in cv["folds"])
        pd.DataFrame(comparisons).to_csv(output_dir / "comparison.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(fold_rows).to_csv(output_dir / "cv_folds.csv", index=False, encoding="utf-8-sig")
        print("COMPLETED SUBJECT:", comparisons[-1], flush=True)
    comparison = pd.DataFrame(comparisons)
    checks = reference_checks(output_dir, subjects, args.seeds, args.epochs)
    if checks:
        pd.DataFrame(checks).to_csv(output_dir / "reference_checks.csv", index=False, encoding="utf-8-sig")
    completed, losses = {"run3": 0, "cv": 0}, []
    for subject in subjects:
        for split, field in (("run3", "runs"), ("cv", "folds")):
            data = json.loads((output_dir / f"{subject}_{split}.json").read_text(encoding="utf-8"))
            if not data["complete"] or not data["all_losses_finite"]:
                raise RuntimeError(f"{subject} {split}: incomplete or non-finite run.")
            for run_result in data[field]:
                if len(run_result["history"]) != args.epochs:
                    raise RuntimeError("Incomplete epoch budget.")
                losses.extend(record["train_loss"] for record in run_result["history"])
                completed[split] += 1
    means = frame["mean_ba"].to_numpy()
    verification = {"completed_subjects": len(comparison), "completed_runs": completed,
                    "total_epoch_losses": len(losses), "all_losses_finite": bool(np.isfinite(losses).all()),
                    "all_summary_metrics_finite": bool(np.isfinite(comparison.iloc[:, 1:].to_numpy()).all()),
                    "mean_run3_ba_distribution": {"min": float(means.min()), "median": float(np.median(means)), "max": float(means.max())},
                    "protected_source_sha256_before": hashes,
                    "protected_files_unchanged": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name] for path in protected},
                    "reference_runs_checked": len(checks),
                    "reference_runs_exactly_match": all(all(row[key] for key in ("loss_curves_bitwise_equal", "final_ba_equal", "initial_state_equal", "batch_orders_equal")) for row in checks),
                    "elapsed_seconds": time.perf_counter() - started}
    write_json(output_dir / "verification.json", verification)
    print("\nALL SUBJECTS: FIVE-SEED RUN3 AND CV\n" + comparison.to_string(index=False), flush=True)
    print("\nVERIFICATION\n" + json.dumps(verification, indent=2), flush=True)
    write_report(output_dir, comparison, configuration, verification)
    if completed != {"run3": len(subjects) * len(args.seeds), "cv": len(subjects) * args.n_folds} or len(comparison) != len(subjects):
        raise RuntimeError("Incomplete subject evaluation.")
    if not verification["all_losses_finite"] or not verification["all_summary_metrics_finite"] or not all(verification["protected_files_unchanged"].values()):
        raise RuntimeError("Evaluation verification failed.")
    if not verification["reference_runs_exactly_match"]:
        raise RuntimeError("New runs differ from existing reference runs; inspect reference_checks.csv.")
    print(f"REPORT: {output_dir / 'report.md'}", flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/evaluation_protocol")
    args = parser.parse_args()
    if args.epochs < 1 or args.n_folds < 2 or len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("epochs>0, n-folds>=2, and at least two distinct seeds are required.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "loading.log").write_text("", encoding="utf-8")
    console = sys.stdout
    with (args.output_dir / "console.log").open("w", encoding="utf-8") as transcript:
        sys.stdout = Transcript(console, transcript)
        try:
            return run(args)
        finally:
            sys.stdout = console


if __name__ == "__main__":
    raise SystemExit(main())
