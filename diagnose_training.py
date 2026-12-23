"""Measure train-set BA, 100-epoch curves, and requested random-trial CV."""

import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch
from torch.utils.data import DataLoader

from benchmark_training import (
    BATCH_SIZE, LEARNING_RATE, ReplaySampler, SEED, evaluate_predictions,
    load_data, seed_everything, state_fingerprint,
)
from model import EEGNet
from test_load_all_subjects import discover_subjects
from test_model import make_loader, require_finite, train_one_epoch


ROOT = Path(__file__).resolve().parent
LONG_SUBJECTS = ("S001", "S010", "S005")


def seed_run(seed=SEED):
    """Control initialization, dropout, and loader RNG with the requested seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def epoch_orders(n_samples, epochs, seed=SEED):
    """Extend the previous experiment's batch schedule without changing its prefix."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return [torch.randperm(n_samples, generator=generator).tolist() for _ in range(epochs)]


def cv_folds(n_samples):
    """User-requested random trial folds; Run3 is never included in these indices."""
    splitter = KFold(n_splits=5, shuffle=True, random_state=SEED)
    return list(splitter.split(np.arange(n_samples)))


def evaluate_training_set(model, loader, device):
    """Measure train BA without changing weights, BN state, mode, or RNG streams."""
    before = state_fingerprint(model.state_dict())
    was_training = model.training
    devices = [device.index if device.index is not None else torch.cuda.current_device()]
    try:
        with torch.random.fork_rng(devices=devices):
            score, counts = evaluate_predictions(model, loader, device)
    finally:
        model.train(was_training)
    unchanged = before == state_fingerprint(model.state_dict())
    if not unchanged:
        raise RuntimeError("Training-set evaluation changed model state.")
    return score, counts


@torch.inference_mode()
def evaluate_class_details(model, loader, device):
    """Return paired predictions and recalls while preserving model and RNG state."""
    before = state_fingerprint(model.state_dict())
    was_training = model.training
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    truth, predictions = [], []
    try:
        with torch.random.fork_rng(devices=devices):
            model.eval()
            for X, y in loader:
                logits = model(X.to(device, non_blocking=True))
                require_finite((logits,), "detailed evaluation")
                truth.extend(y.tolist())
                predictions.extend(logits.argmax(1).cpu().tolist())
    finally:
        model.train(was_training)
    if before != state_fingerprint(model.state_dict()):
        raise RuntimeError("Detailed evaluation changed model state.")
    truth, predictions = np.asarray(truth), np.asarray(predictions)
    confusion = np.bincount(2 * truth + predictions, minlength=4).reshape(2, 2)
    totals = confusion.sum(axis=1)
    if np.any(totals == 0):
        raise ValueError("Detailed binary BA requires both true classes.")
    recalls = confusion.diagonal() / totals
    return {"truth": truth.tolist(), "predictions": predictions.tolist(),
            "prediction_counts": confusion.sum(axis=0).tolist(),
            "confusion_matrix": confusion.tolist(), "recall_0": float(recalls[0]),
            "recall_1": float(recalls[1]), "ba": float(recalls.mean())}


def train_diagnostic(subject, data, epochs, tag, initial_state, output_dir, *, train_eval_every=20, print_every=20,
                     seed=SEED, record_train_recalls=False):
    """Use the unchanged optimizer/model for a fixed budget; retain best and last state."""
    if train_eval_every < 1 or print_every < 1 or print_every % train_eval_every:
        raise ValueError("Evaluation/printing intervals must be positive; printing must coincide with evaluation.")
    device = torch.device("cuda:0")
    seed_run(seed)
    model = EEGNet().to(device)
    model.load_state_dict(initial_state)
    X_train, y_train, X_val, y_val = data
    base_loader = make_loader(X_train, y_train, BATCH_SIZE, shuffle=False)
    orders = epoch_orders(len(y_train), epochs, seed=seed)
    sampler = ReplaySampler(orders)
    train_loader = DataLoader(base_loader.dataset, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=0, pin_memory=True)
    train_eval_loader = make_loader(X_train, y_train, BATCH_SIZE, shuffle=False)
    val_loader = make_loader(X_val, y_val, BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    initial_hash = state_fingerprint(model.state_dict())
    seed_run(seed)
    history, best_state = [], None
    best_score, best_epoch = -float("inf"), 0
    for epoch in range(epochs):
        sampler.epoch = epoch
        loss = train_one_epoch(model, train_loader, optimizer, device)
        val_ba, val_counts = evaluate_predictions(model, val_loader, device)
        if not np.isfinite(loss):
            raise FloatingPointError(f"{subject} {tag}: non-finite loss at epoch {epoch + 1}.")
        record = {"epoch": epoch + 1, "train_loss": loss, "val_ba": val_ba,
                  "val_pred_0": val_counts[0], "val_pred_1": val_counts[1]}
        if (epoch + 1) % train_eval_every == 0 or epoch + 1 == epochs:
            if record_train_recalls:
                details = evaluate_class_details(model, train_eval_loader, device)
                train_ba, train_counts = details["ba"], details["prediction_counts"]
                record.update(train_recall_0=details["recall_0"], train_recall_1=details["recall_1"])
            else:
                train_ba, train_counts = evaluate_training_set(model, train_eval_loader, device)
            record.update(train_ba=train_ba, train_pred_0=train_counts[0], train_pred_1=train_counts[1])
        if (epoch + 1) % print_every == 0 or epoch + 1 == epochs:
            print(f"{subject} {tag} epoch {epoch + 1}/{epochs}: loss={loss:.8f}, "
                  f"train_BA={record['train_ba']:.6f}, train_pred={[record['train_pred_0'], record['train_pred_1']]}, "
                  f"val_BA={val_ba:.6f}, val_pred={val_counts}, all_finite=True", flush=True)
        history.append(record)
        if val_ba > best_score:
            best_score, best_epoch = val_ba, epoch + 1
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    require_finite(model.parameters(), "diagnostic final parameters")
    require_finite(model.buffers(), "diagnostic final buffers")
    last_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    final = history[-1]
    result = {"subject": subject, "tag": tag, "epochs": epochs, "seed": seed,
              "train_n": len(y_train), "val_n": len(y_val),
              "train_label_counts": np.bincount(y_train, minlength=2).tolist(),
              "val_label_counts": np.bincount(y_val, minlength=2).tolist(),
              "final_train_ba": final["train_ba"], "final_val_ba": final["val_ba"],
              "train_prediction_counts": [final["train_pred_0"], final["train_pred_1"]],
              "val_prediction_counts": [final["val_pred_0"], final["val_pred_1"]],
              "first_loss": history[0]["train_loss"], "last_loss": final["train_loss"],
              "best_val_ba": best_score, "best_epoch": best_epoch,
              "all_finite": bool(np.isfinite([item["train_loss"] for item in history]).all()),
              "train_evaluation_state_unchanged": True, "initial_state_sha256": initial_hash,
              "batch_orders_sha256": hashlib.sha256(json.dumps(orders).encode()).hexdigest(),
              "history": history}
    checkpoint = output_dir / "checkpoints" / f"{subject}_{tag}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"best_state": best_state, "last_state": last_state, "best_epoch": best_epoch,
                "best_val_ba": best_score, "model_config": {name: getattr(model, name) for name in
                  ("time_points", "num_classes", "F1", "D", "F2", "kernel_length", "dropout")},
                "epochs": epochs, "subject": subject, "label_map": {"rest": 0, "move": 1}}, checkpoint)
    result["checkpoint"] = str(checkpoint.relative_to(output_dir))
    del model, optimizer, best_state, last_state, base_loader, train_loader, train_eval_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()
    return result


def compare_previous(result, previous):
    old_losses = np.array([row["train_loss"] for row in previous["history"]])
    new_losses = np.array([row["train_loss"] for row in result["history"][:20]])
    return {"same_initial_state": result["initial_state_sha256"] == previous["initial_state_sha256"],
            "same_batch_orders": result["batch_orders_sha256"] == previous["batch_orders_sha256"],
            "val_ba_equal": result["final_val_ba"] == previous["final_val_ba"],
            "val_prediction_counts_equal": result["val_prediction_counts"] == previous["final_prediction_counts"],
            "loss_curves_bitwise_equal": bool(np.array_equal(new_losses, old_losses)),
            "loss_max_abs_difference": float(np.abs(new_losses - old_losses).max())}


def persist(report, output_dir):
    (output_dir / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def subject_rows(report):
    return [{"subject": row["subject"], "train_BA": row["final_train_ba"],
             "train_pred_0": row["train_prediction_counts"][0], "train_pred_1": row["train_prediction_counts"][1],
             "val_BA": row["final_val_ba"], "val_pred_0": row["val_prediction_counts"][0],
             "val_pred_1": row["val_prediction_counts"][1], "train_n": row["train_n"],
             "val_matches_previous": row["previous_comparison"]["val_ba_equal"] and row["previous_comparison"]["val_prediction_counts_equal"]}
            for row in report["subjects_20"]]


def long_rows(report):
    return [{"subject": result["subject"], **row} for result in report["long_runs"]
            for row in result["history"] if "train_ba" in row]


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def create_plots(report, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = subject_rows(report)
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(13, 4.5), layout="constrained")
    ax.bar(x - .2, [row["train_BA"] for row in rows], .4, label="Train set (eval mode)", color="#008577")
    ax.bar(x + .2, [row["val_BA"] for row in rows], .4, label="Run3 validation", color="#EA7C39")
    ax.set_xticks(x, [row["subject"] for row in rows], rotation=45)
    ax.set(ylim=(0, 1.05), ylabel="Balanced accuracy", title="Final epoch 20: train-set evaluation and separate Run3")
    ax.legend()
    fig.savefig(output_dir / "train_vs_val_20epochs.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
    for column, result in enumerate(report["long_runs"]):
        history = result["history"]
        epochs = [row["epoch"] for row in history]
        measured = [row for row in history if "train_ba" in row]
        axes[0, column].plot(epochs, [row["train_loss"] for row in history], color="#475569")
        axes[0, column].set(title=f"{result['subject']} / 100 epochs", ylabel="Train loss")
        axes[1, column].plot([row["epoch"] for row in measured], [row["train_ba"] for row in measured],
                             "o--", color="#008577", label="Train BA (every 20 epochs)")
        axes[1, column].plot(epochs, [row["val_ba"] for row in history], color="#EA7C39", label="Run3 BA (every epoch)")
        axes[1, column].set(xlabel="Epoch", ylabel="Balanced accuracy", ylim=(0, 1.05))
        axes[1, column].legend(fontsize=8)
        for ax in axes[:, column]:
            ax.grid(alpha=.2)
    fig.savefig(output_dir / "long_training_curves.png", dpi=160)
    plt.close(fig)


def write_report(report, output_dir):
    subjects = subject_rows(report)
    measured = long_rows(report)
    folds = [{"fold": row["fold"], "train_n": row["train_n"], "val_n": row["val_n"],
              "heldout_BA": row["final_val_ba"], "pred_0": row["val_prediction_counts"][0],
              "pred_1": row["val_prediction_counts"][1]} for row in report["cv_folds"]]
    write_table(output_dir / "subjects_20epochs.csv", subjects)
    write_table(output_dir / "long_runs_every20.csv", measured)
    write_table(output_dir / "s001_cv_folds.csv", folds)
    lines = ["# Train BA, longer training and random-trial CV observations", "", "## Method", "",
             "Unchanged model/optimizer hyperparameters from the previous 20-epoch run; CUDA and seed 42. "
             "Training-set BA is measured with eval/inference mode, unchanged model state and preserved RNG states. "
             "20-epoch results are final-state metrics, not best-checkpoint metrics.", "",
             "The user explicitly requested random trial CV for this diagnostic, overriding the project's usual "
             "run-based-only comparison. CV uses KFold(5, shuffle=True, random_state=42) on S001 Run1+Run2 only; "
             "each fold is trained for 20 epochs on 80 trials and evaluated on 20. Run3 is excluded from all CV folds. "
             "The main comparison is with the independent 20-epoch Run3 result (100 training trials, 10 validation trials).", "",
             "100-epoch runs are restarted from the same initialization and run for the full requested budget, "
             "without early stopping. Best validation checkpoints and final states are both saved.", "",
             "```json", json.dumps(report["configuration"], indent=2), "```", "",
             "## All subjects at epoch 20", "",
             "|Subject|Train BA|Train pred 0/1|Run3 BA|Run3 pred 0/1|Matches previous validation|",
             "|---|---:|---:|---:|---:|---|"]
    for row in subjects:
        lines.append(f"|{row['subject']}|{row['train_BA']:.6f}|{row['train_pred_0']}/{row['train_pred_1']}|{row['val_BA']:.6f}|{row['val_pred_0']}/{row['val_pred_1']}|{row['val_matches_previous']}|")
    lines += ["", "```json", json.dumps(report["distributions"], indent=2), "```", "",
              "![Train and validation BA](train_vs_val_20epochs.png)", "", "## Longer training: measured every 20 epochs", "",
              "|Subject|Epoch|Train loss|Train BA|Run3 BA|Run3 pred 0/1|", "|---|---:|---:|---:|---:|---:|"]
    for row in measured:
        lines.append(f"|{row['subject']}|{row['epoch']}|{row['train_loss']:.8f}|{row['train_ba']:.6f}|{row['val_ba']:.6f}|{row['val_pred_0']}/{row['val_pred_1']}|")
    lines += ["", "![100-epoch curves](long_training_curves.png)", "", "## S001 random trial cross-validation", "",
              "|Fold|Train trials|Held-out trials|Held-out BA|Held-out pred 0/1|", "|---|---:|---:|---:|---:|"]
    for row in folds:
        lines.append(f"|{row['fold']}|{row['train_n']}|{row['val_n']}|{row['heldout_BA']:.6f}|{row['pred_0']}/{row['pred_1']}|")
    lines += ["", "```json", json.dumps(report["cv_comparison"], indent=2), "```", "",
              "## Execution and source integrity", "", "```json",
              json.dumps({"completed_subjects": len(subjects), "errors": report["errors"],
                          "all_losses_finite": report["all_losses_finite"],
                          "protected_files_unchanged": report["protected_files_unchanged"]}, indent=2), "```", "",
              "[All epoch records and fold indices](results.json) · [Subject metrics](subjects_20epochs.csv) · "
              "[Long-run checkpoints](long_runs_every20.csv) · [Fold metrics](s001_cv_folds.csv) · [Loading output](loading.log)", "",
              "[Previous 20-epoch report](../short_training_20epochs/report.md)"]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "training_diagnostics")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required.")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "loading.log").write_text("", encoding="utf-8")
    protected = [ROOT / name for name in ("data_utils.py", "preprocess.py", "model.py")]
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    previous = json.loads((ROOT / "reports" / "short_training_20epochs" / "results.json").read_text(encoding="utf-8"))
    old_by_subject = {row["subject"]: row for row in previous["subjects"]}
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_everything()
    base_model = EEGNet()
    initial_state = {name: tensor.detach().cpu().clone() for name, tensor in base_model.state_dict().items()}
    optimizer = torch.optim.Adam(base_model.parameters(), lr=LEARNING_RATE)
    defaults = json.loads(json.dumps(optimizer.defaults))
    if defaults != previous["configuration"]["optimizer_defaults"]:
        raise RuntimeError("Optimizer defaults differ from the previous experiment.")
    configuration = {"optimizer": "Adam", "optimizer_defaults": defaults, "batch_size": BATCH_SIZE,
                     "loss": "CrossEntropyLoss", "class_weights": None, "scheduler": None,
                     "model": previous["configuration"]["model"], "seed": SEED,
                     "torch": torch.__version__, "cuda": torch.version.cuda,
                     "gpu": torch.cuda.get_device_name(0), "subjects_epochs": 20, "long_epochs": 100,
                     "cv_epochs_per_fold": 20, "cv": "KFold(n_splits=5, shuffle=True, random_state=42)",
                     "early_stopping": "not applied to the explicitly requested fixed-epoch diagnostic runs"}
    report = {"configuration": configuration, "subjects_20": [], "long_runs": [], "cv_folds": [], "errors": []}
    print("UNCHANGED CONFIGURATION\n" + json.dumps(configuration, indent=2), flush=True)
    subjects = discover_subjects(ROOT / "Training set")
    cache = {}
    for number, subject in enumerate(subjects, 1):
        print(f"\n20-EPOCH SUBJECT {number}/{len(subjects)}: {subject}", flush=True)
        try:
            data = load_data(subject, output_dir)
            if subject in LONG_SUBJECTS:
                cache[subject] = data
            result = train_diagnostic(subject, data, 20, "20epochs", initial_state, output_dir)
            result["previous_comparison"] = compare_previous(result, old_by_subject[subject])
            print(f"{subject} PREVIOUS COMPARISON: {result['previous_comparison']}", flush=True)
            report["subjects_20"].append(result)
        except Exception as error:
            print(f"Warning: {subject}: {type(error).__name__}: {error}; continuing.", flush=True)
            report["errors"].append({"stage": "20epochs", "subject": subject, "error": str(error)})
        persist(report, output_dir)
    rows = subject_rows(report)
    print("\nALL 17 SUBJECTS: TRAIN EVAL AND RUN3", flush=True)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)
    report["distributions"] = {}
    for split, key in (("train", "final_train_ba"), ("val", "final_val_ba")):
        scores = [row[key] for row in report["subjects_20"]]
        report["distributions"][split] = {"n": len(scores), "min": min(scores), "median": float(np.median(scores)), "max": max(scores)}
    print("TRAIN/VAL BA DISTRIBUTIONS:", report["distributions"], flush=True)
    by_subject = {row["subject"]: row for row in report["subjects_20"]}
    for subject in LONG_SUBJECTS:
        print(f"\n100-EPOCH DIAGNOSTIC: {subject} (no early stop)", flush=True)
        result = train_diagnostic(subject, cache[subject], 100, "100epochs", initial_state, output_dir)
        at20 = result["history"][19]
        reference = by_subject[subject]
        result["epoch20_reproduces_short_run"] = {
            "train_loss_equal": at20["train_loss"] == reference["last_loss"],
            "train_ba_equal": at20["train_ba"] == reference["final_train_ba"],
            "val_ba_equal": at20["val_ba"] == reference["final_val_ba"]}
        print(f"{subject} EPOCH20 CONSISTENCY: {result['epoch20_reproduces_short_run']}", flush=True)
        report["long_runs"].append(result)
        persist(report, output_dir)
    X, y, _, _ = cache["S001"]
    for fold, (train_index, val_index) in enumerate(cv_folds(len(y)), 1):
        print(f"\nS001 RANDOM TRIAL CV FOLD {fold}/5: train={len(train_index)}, heldout={len(val_index)}, epochs=20", flush=True)
        print(f"Train labels={np.bincount(y[train_index], minlength=2).tolist()}, heldout labels={np.bincount(y[val_index], minlength=2).tolist()}", flush=True)
        data = X[train_index], y[train_index], X[val_index], y[val_index]
        result = train_diagnostic("S001", data, 20, f"cv_fold{fold}", initial_state, output_dir)
        result.update(fold=fold, train_indices=train_index.tolist(), val_indices=val_index.tolist())
        report["cv_folds"].append(result)
        persist(report, output_dir)
    scores = [row["final_val_ba"] for row in report["cv_folds"]]
    run3_ba = by_subject["S001"]["final_val_ba"]
    report["cv_comparison"] = {"fold_BAs": scores, "mean_cv_BA": float(np.mean(scores)),
                               "Run3_BA_at_20epochs": run3_ba,
                               "CV_mean_minus_Run3": float(np.mean(scores) - run3_ba),
                               "CV_epochs_per_fold": 20, "CV_train_trials_per_fold": 80,
                               "CV_val_trials_per_fold": 20, "Run3_train_trials": len(y), "Run3_val_trials": len(cache["S001"][3])}
    all_runs = report["subjects_20"] + report["long_runs"] + report["cv_folds"]
    report["all_losses_finite"] = all(row["all_finite"] for row in all_runs)
    report["protected_files_unchanged"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name] for path in protected}
    print("\n100-EPOCH CHECKPOINTS:\n" + pd.DataFrame(long_rows(report)).to_string(index=False), flush=True)
    print("CV COMPARISON:", report["cv_comparison"], flush=True)
    print("ALL LOSSES FINITE:", report["all_losses_finite"], flush=True)
    print("PROTECTED FILES:", report["protected_files_unchanged"], flush=True)
    persist(report, output_dir)
    create_plots(report, output_dir)
    write_report(report, output_dir)
    print(f"REPORT: {output_dir / 'report.md'}", flush=True)
    return 0 if len(rows) == len(subjects) and not report["errors"] and report["all_losses_finite"] and all(report["protected_files_unchanged"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
