"""Fixed 100-epoch GPU runs and user-requested random-trial CV for all subjects."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from benchmark_training import BATCH_SIZE, LEARNING_RATE, SEED, load_data, seed_everything
from diagnose_training import cv_folds, train_diagnostic, write_table
from model import EEGNet
from test_load_all_subjects import discover_subjects


ROOT = Path(__file__).resolve().parent


def best_epoch_facts(history):
    """Keep all ties and distinguish first attainment from later equal maxima."""
    maximum = max(row["val_ba"] for row in history)
    epochs = [row["epoch"] for row in history if row["val_ba"] == maximum]
    return {"best_val_ba": maximum, "best_epoch_first": epochs[0], "best_epoch_last": epochs[-1],
            "all_best_epochs": epochs, "first_best_in_80_100": 80 <= epochs[0] <= 100,
            "any_best_in_80_100": any(80 <= epoch <= 100 for epoch in epochs)}


def prediction_collapse_facts(history):
    """Describe epoch-end train predictions without extrapolating between checks."""
    measured = [row for row in history if "train_pred_0" in row]
    single = [row for row in measured if row["train_pred_0"] == 0 or row["train_pred_1"] == 0]
    mixed = [row for row in measured if row["train_pred_0"] > 0 and row["train_pred_1"] > 0]
    classes = sorted({0 if row["train_pred_1"] == 0 else 1 for row in single})
    return {"epoch_end_evaluations": len(measured), "single_class_epochs": [row["epoch"] for row in single],
            "mixed_class_epochs": [row["epoch"] for row in mixed],
            "single_class_epoch_count": len(single), "mixed_class_epoch_count": len(mixed),
            "first_mixed_epoch": mixed[0]["epoch"] if mixed else None,
            "last_mixed_epoch": mixed[-1]["epoch"] if mixed else None,
            "all_epochs_single_class": len(single) == len(measured),
            "same_single_class_at_every_epoch": len(single) == len(measured) and len(classes) == 1,
            "single_classes_observed": classes}


def persist(report, output_dir):
    (output_dir / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def combined_rows(report):
    rows = []
    for subject in report["subject_ids"]:
        entry = report["subjects"].get(subject, {})
        if "run100" not in entry or len(entry.get("cv_folds", [])) != 5:
            continue
        result = entry["run100"]
        scores = [fold["final_val_ba"] for fold in entry["cv_folds"]]
        rows.append({"subject": subject, "train_n": result["train_n"],
                     "Run3_BA_final100": result["final_val_ba"], "CV_mean20": float(np.mean(scores)),
                     "CV_minus_Run3": float(np.mean(scores) - result["final_val_ba"]),
                     "best_epoch_first": result["best_epoch_first"], "best_epoch_last": result["best_epoch_last"],
                     "best_Run3_BA": result["best_val_ba"],
                     **{f"CV_fold{i}": score for i, score in enumerate(scores, 1)}})
    return rows


def print_final_tables(report):
    rows = combined_rows(report)
    print("\nALL SUBJECTS: FINAL100 RUN3 AND 20-EPOCH CV", flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    print("DISTRIBUTIONS:", report["distributions"], flush=True)
    print("BEST-EPOCH COUNTS:", report["best_epoch_counts"], flush=True)
    print("\nS011 EVERY 10 EPOCHS (TRAIN PREDICTIONS):", flush=True)
    print(pd.DataFrame(report["s011_every10"]).to_string(index=False), flush=True)
    print("S011 ALL 100 EPOCH-END PREDICTION FACTS:", report["s011_prediction_facts"], flush=True)
    print("ALL LOSS VALUES FINITE:", report["all_losses_finite"], flush=True)
    print("SOURCE INTEGRITY:", report["protected_files_unchanged"], flush=True)


def write_outputs(report, output_dir):
    combined = combined_rows(report)
    checkpoints, fold_rows = [], []
    for subject, entry in report["subjects"].items():
        if "run100" in entry:
            for row in entry["run100"]["history"]:
                if row["epoch"] % 20 == 0:
                    checkpoints.append({"subject": subject, **row})
        for result in entry.get("cv_folds", []):
            fold_rows.append({"subject": subject, "fold": result["fold"], "train_n": result["train_n"],
                              "val_n": result["val_n"], "BA": result["final_val_ba"],
                              "pred_0": result["val_prediction_counts"][0], "pred_1": result["val_prediction_counts"][1]})
    write_table(output_dir / "subject_comparison.csv", combined)
    write_table(output_dir / "all_subjects_every20.csv", checkpoints)
    write_table(output_dir / "all_cv_folds.csv", fold_rows)
    write_table(output_dir / "s011_every10.csv", report["s011_every10"])
    write_table(output_dir / "s011_every_epoch.csv", report["subjects"]["S011"]["run100"]["history"])
    lines = ["# All 17 subjects: 100 epochs and random-trial five-fold CV", "", "## Protocol", "",
             "Same model, preprocessing, Adam, learning rate, dropout, batch size and RNG seed as the previous experiments. "
             "All 100-epoch runs finish the requested budget; best checkpoints do not replace final-state metrics. "
             "Best epoch means the first epoch attaining the highest Run3 BA; all ties are retained in results.json.", "",
             "Per the user's explicit request, random trial KFold(5, shuffle=True, random_state=42) is used only within "
             "the available Run1+Run2 data. Run3 is excluded. Each fold is freshly initialized and trained for 20 epochs. "
             "S006 splits 75 trials into 60/15; S007 has only Run1 and splits 50 trials into 40/10; other subjects use 80/20. "
             "The table compares CV at 20 epochs with Run3 at 100 epochs, so their training budgets and validation sizes differ.", "",
             "Train BA is an eval/inference-mode measurement with model state and RNG state unchanged. "
             "For S011 it is measured after every epoch and printed every 10 epochs. This describes epoch-end predictions, not every minibatch.", "",
             "```json", json.dumps(report["configuration"], indent=2), "```", "", "## Final100 versus CV", "",
             "|Subject|Final Run3 BA|CV mean BA|CV minus Run3|First best epoch|Last equal-best epoch|Best Run3 BA|",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in combined:
        lines.append(f"|{row['subject']}|{row['Run3_BA_final100']:.6f}|{row['CV_mean20']:.6f}|{row['CV_minus_Run3']:+.6f}|{row['best_epoch_first']}|{row['best_epoch_last']}|{row['best_Run3_BA']:.6f}|")
    lines += ["", "```json", json.dumps({"distributions": report["distributions"], "best_epoch_counts": report["best_epoch_counts"]}, indent=2), "```", "",
              "The count of late best epochs alone is not used here to determine convergence.", "",
              "![Run3 and CV comparison](run3_vs_cv.png)", "", "## Five fold scores", "",
              "|Subject|Fold1|Fold2|Fold3|Fold4|Fold5|Mean|", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in combined:
        lines.append("|" + row["subject"] + "|" + "|".join(f"{row[f'CV_fold{i}']:.6f}" for i in range(1, 6)) + f"|{row['CV_mean20']:.6f}|")
    lines += ["", "## Every 20 epochs", "",
              "|Subject|Epoch|Train loss|Train BA|Run3 BA|Run3 predictions 0/1|", "|---|---:|---:|---:|---:|---:|"]
    for row in checkpoints:
        lines.append(f"|{row['subject']}|{row['epoch']}|{row['train_loss']:.8f}|{row['train_ba']:.6f}|{row['val_ba']:.6f}|{row['val_pred_0']}/{row['val_pred_1']}|")
    lines += ["", "## S011 every 10 epochs", "", "|Epoch|Train loss|Train BA|Train predictions 0/1|Run3 BA|", "|---|---:|---:|---:|---:|"]
    for row in report["s011_every10"]:
        lines.append(f"|{row['epoch']}|{row['train_loss']:.8f}|{row['train_ba']:.6f}|{row['train_pred_0']}/{row['train_pred_1']}|{row['val_ba']:.6f}|")
    lines += ["", "```json", json.dumps(report["s011_prediction_facts"], indent=2), "```", "",
              "![S011 complete curve](s011_curve.png)", "", "## Integrity", "", "```json",
              json.dumps({"completed_subjects": len(combined), "completed_CV_folds": len(fold_rows),
                          "all_losses_finite": report["all_losses_finite"], "all_requested_epochs_completed": report["all_requested_epochs_completed"],
                          "protected_files_unchanged": report["protected_files_unchanged"], "errors": report["errors"]}, indent=2), "```", "",
              "[Complete records and split indices](results.json) · [Subject comparison](subject_comparison.csv) · "
              "[Every 20 epochs](all_subjects_every20.csv) · [All 85 fold results](all_cv_folds.csv) · "
              "[S011 every 10 epochs](s011_every10.csv) · [S011 all 100 evaluations](s011_every_epoch.csv)"]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_results(report, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = combined_rows(report)
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(13, 4.5), layout="constrained")
    ax.bar(x - .2, [row["Run3_BA_final100"] for row in rows], .4, label="Run3 / final epoch 100", color="#EA7C39")
    ax.bar(x + .2, [row["CV_mean20"] for row in rows], .4, label="Random-trial CV / mean of 5 folds, 20 epochs", color="#008577")
    ax.set_xticks(x, [row["subject"] for row in rows], rotation=45)
    ax.set(ylim=(0, 1.05), ylabel="Balanced accuracy", title="Observed Run3 and random-trial CV scores (different training budgets)")
    ax.legend(fontsize=9)
    fig.savefig(output_dir / "run3_vs_cv.png", dpi=160)
    plt.close(fig)
    history = report["subjects"]["S011"]["run100"]["history"]
    x = [row["epoch"] for row in history]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    axes[0].plot(x, [row["train_loss"] for row in history], color="#475569")
    axes[0].set(title="S011 / every epoch-end evaluation", ylabel="Train loss")
    axes[1].plot(x, [row["train_ba"] for row in history], label="Train BA", color="#008577")
    axes[1].plot(x, [row["val_ba"] for row in history], label="Run3 BA", color="#EA7C39")
    axes[1].set(ylabel="Balanced accuracy", ylim=(0, 1.05))
    axes[1].legend()
    axes[2].plot(x, [row["train_pred_0"] for row in history], label="Train predicted 0", color="#008577")
    axes[2].plot(x, [row["train_pred_1"] for row in history], label="Train predicted 1", color="#EA7C39")
    axes[2].set(xlabel="Epoch", ylabel="Prediction count")
    axes[2].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(output_dir / "s011_curve.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "all_subjects_100epochs_cv")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "loading.log").write_text("", encoding="utf-8")
    protected = [ROOT / name for name in ("data_utils.py", "preprocess.py", "model.py")]
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    baseline = json.loads((ROOT / "reports" / "short_training_20epochs" / "results.json").read_text(encoding="utf-8"))
    old_subjects = {row["subject"]: row for row in baseline["subjects"]}
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_everything()
    base_model = EEGNet()
    initial_state = {name: tensor.detach().cpu().clone() for name, tensor in base_model.state_dict().items()}
    optimizer = torch.optim.Adam(base_model.parameters(), lr=LEARNING_RATE)
    defaults = json.loads(json.dumps(optimizer.defaults))
    if defaults != baseline["configuration"]["optimizer_defaults"]:
        raise RuntimeError("Optimizer settings changed from baseline.")
    subjects = discover_subjects(ROOT / "Training set")
    report = {"configuration": {"optimizer": "Adam", "optimizer_defaults": defaults, "batch_size": BATCH_SIZE,
              "loss": "CrossEntropyLoss", "class_weights": None, "scheduler": None,
              "model": baseline["configuration"]["model"], "seed": SEED, "run_epochs": 100, "cv_epochs_per_fold": 20,
              "CV": "random-trial KFold(5, shuffle=True, random_state=42); Run3 excluded",
              "early_stopping": "disabled for the user-requested full 100-epoch diagnostic",
              "best_epoch_rule": "first attainment; all equal-best epochs also recorded",
              "S011_train_evaluation_interval": 1, "S011_print_interval": 10,
              "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda},
              "subject_ids": subjects, "subjects": {}, "errors": []}
    print("UNCHANGED CONFIGURATION\n" + json.dumps(report["configuration"], indent=2), flush=True)
    for number, subject in enumerate(subjects, 1):
        print(f"\n=== SUBJECT {number}/{len(subjects)}: {subject} / 100 epochs + 5 CV folds ===", flush=True)
        entry = {"cv_folds": []}
        report["subjects"][subject] = entry
        try:
            data = load_data(subject, output_dir)
        except Exception as error:
            report["errors"].append({"subject": subject, "stage": "load", "error": str(error)})
            print(f"Warning: {subject}: loading failed: {error}; continuing.", flush=True)
            persist(report, output_dir)
            continue
        try:
            result = train_diagnostic(subject, data, 100, "100epochs_all", initial_state, output_dir,
                                      train_eval_every=1 if subject == "S011" else 20,
                                      print_every=10 if subject == "S011" else 20)
            result.update(best_epoch_facts(result["history"]))
            old = old_subjects[subject]
            result["first20_loss_max_abs_difference_vs_baseline"] = float(np.max(np.abs(
                np.array([row["train_loss"] for row in result["history"][:20]]) -
                np.array([row["train_loss"] for row in old["history"]]))))
            entry["run100"] = result
            print(f"{subject} RUN100 FINAL: BA={result['final_val_ba']:.6f}, best_first_epoch={result['best_epoch_first']}, "
                  f"best_BA={result['best_val_ba']:.6f}, last_equal_best_epoch={result['best_epoch_last']}, "
                  f"first20_loss_delta={result['first20_loss_max_abs_difference_vs_baseline']}", flush=True)
        except Exception as error:
            report["errors"].append({"subject": subject, "stage": "100epochs", "error": str(error)})
            print(f"Warning: {subject}: 100-epoch run failed: {error}; continuing CV.", flush=True)
        persist(report, output_dir)
        X, y = data[:2]
        for fold, (train_index, val_index) in enumerate(cv_folds(len(y)), 1):
            print(f"{subject} CV {fold}/5: train={len(train_index)}, heldout={len(val_index)}, "
                  f"train_labels={np.bincount(y[train_index], minlength=2).tolist()}, "
                  f"heldout_labels={np.bincount(y[val_index], minlength=2).tolist()}", flush=True)
            try:
                split = X[train_index], y[train_index], X[val_index], y[val_index]
                result = train_diagnostic(subject, split, 20, f"cv_fold{fold}_all", initial_state, output_dir)
                result.update(fold=fold, train_indices=train_index.tolist(), val_indices=val_index.tolist())
                entry["cv_folds"].append(result)
            except Exception as error:
                report["errors"].append({"subject": subject, "stage": f"CV {fold}", "error": str(error)})
                print(f"Warning: {subject} CV {fold}: {error}; continuing.", flush=True)
            persist(report, output_dir)
        scores = [row["final_val_ba"] for row in entry["cv_folds"]]
        print(f"{subject} CV FOLD BAs: {scores}; mean={float(np.mean(scores)) if scores else None}", flush=True)
    rows = combined_rows(report)
    report["distributions"] = {}
    for name, key in (("Run3_final100", "Run3_BA_final100"), ("CV_mean20", "CV_mean20")):
        scores = [row[key] for row in rows]
        report["distributions"][name] = {"n": len(scores), "min": min(scores), "median": float(np.median(scores)), "max": max(scores)}
    full_runs = [entry["run100"] for entry in report["subjects"].values() if "run100" in entry]
    report["best_epoch_counts"] = {
        "first_best_in_80_100": sum(row["first_best_in_80_100"] for row in full_runs),
        "any_equal_best_in_80_100": sum(row["any_best_in_80_100"] for row in full_runs),
        "subjects_first_best_in_80_100": [row["subject"] for row in full_runs if row["first_best_in_80_100"]],
        "subjects_any_equal_best_in_80_100": [row["subject"] for row in full_runs if row["any_best_in_80_100"]]}
    s011_history = report["subjects"]["S011"]["run100"]["history"]
    report["s011_every10"] = [row for row in s011_history if row["epoch"] % 10 == 0]
    report["s011_prediction_facts"] = prediction_collapse_facts(s011_history)
    all_runs = full_runs + [fold for entry in report["subjects"].values() for fold in entry["cv_folds"]]
    report["all_losses_finite"] = all(row["all_finite"] for row in all_runs)
    report["all_requested_epochs_completed"] = len(full_runs) == len(subjects) and all(row["epochs"] == 100 for row in full_runs) and all(
        len(entry["cv_folds"]) == 5 and all(fold["epochs"] == 20 for fold in entry["cv_folds"]) for entry in report["subjects"].values())
    report["protected_files_unchanged"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name] for path in protected}
    print_final_tables(report)
    persist(report, output_dir)
    plot_results(report, output_dir)
    write_outputs(report, output_dir)
    print(f"REPORT: {output_dir / 'report.md'}", flush=True)
    return 0 if not report["errors"] and report["all_requested_epochs_completed"] and report["all_losses_finite"] and all(report["protected_files_unchanged"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
