"""Evaluate 3-second overlapping training crops against the saved 8-30 Hz A baseline."""

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import pandas as pd
import torch

from data_utils import extract_trials, load_run
from diagnose_training import cv_folds
from evaluate import DEFAULT_SEEDS, ROOT, _prepare_runtime, _save_json, protocol_config
from overlap_augmentation import augment_training_trials, preprocess_full_trials, train_case
from run_evaluation import Transcript
from run_filter_band_experiment import array_hash
from test_load_all_subjects import discover_subjects


BASELINE = ROOT / "reports/filter_band_experiment/A"
CORE_FILES = ("model.py", "data_utils.py", "preprocess.py", "evaluate.py", "diagnose_training.py",
              "benchmark_training.py", "test_model.py", "run_filter_band_experiment.py",
              "overlap_augmentation.py", "run_overlap_augmentation.py")


def load_raw_subject(subject):
    training, validation, provenance = [], None, []
    for run in (1, 2, 3):
        path = ROOT / "Training set" / f"{subject}-{run:03d}_eeg.csv"
        if not path.is_file():
            if run == 2:
                print(f"Warning: {subject} Run2 missing; using available Run1.")
                continue
            raise FileNotFoundError(path)
        df, channels = load_run(path)
        X, y, offsets = extract_trials(df, channels, sfreq=250, win_sec=5.0)
        if X.shape[1:] != (8, 1250) or not len(X) or not np.isfinite(X).all():
            raise ValueError(f"{subject} Run{run}: invalid raw trials.")
        provenance.append({"run": run, "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "raw_trials_sha256": array_hash(X), "labels_sha256": array_hash(y),
                           "n_trials": len(y), "label_counts": np.bincount(y, minlength=2).tolist(), "offsets": offsets})
        if run in (1, 2):
            training.append((X, y))
        else:
            validation = X, y
    return (np.concatenate([item[0] for item in training]), np.concatenate([item[1] for item in training]),
            *validation), provenance


def load_logged(subject, output_dir):
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw, provenance = load_raw_subject(subject)
    with (output_dir / "loading.log").open("a", encoding="utf-8") as handle:
        handle.write(captured.getvalue())
        for item in caught:
            handle.write(f"Warning: {item.message}\n")
    for line in captured.getvalue().splitlines():
        if line.startswith("Warning:"):
            print(line, flush=True)
    for item in caught:
        print(f"Warning: {subject}: {item.message}", flush=True)
    baseline = json.loads((BASELINE / f"{subject}.json").read_text(encoding="utf-8"))
    if provenance != baseline["raw_provenance"]:
        raise RuntimeError(f"{subject}: raw trials differ from the A baseline.")
    X, y, X_val, y_val = raw
    full_X, full_val = preprocess_full_trials(X), preprocess_full_trials(X_val)
    hashes = [array_hash(value) for value in (full_X, y, full_val, y_val)]
    if hashes != baseline["processed_array_sha256"]:
        raise RuntimeError(f"{subject}: unchanged 5-second A preprocessing does not reproduce baseline arrays.")
    if len(y_val) != 10:
        raise RuntimeError(f"{subject}: expected 10 unaugmented Run3 trials.")
    print(f"{subject}: raw train={X.shape}, Run3={X_val.shape}; raw hashes and full-window A preprocessing match baseline", flush=True)
    return raw, (full_X, full_val), provenance, baseline


def direction(run3_delta, cv_delta, tolerance=1e-12):
    def sign(value):
        return 1 if value > tolerance else -1 if value < -tolerance else 0
    r, c = sign(run3_delta), sign(cv_delta)
    if r and c:
        return "both_up" if r == c == 1 else "both_down" if r == c == -1 else "opposite"
    return "run3_only" if r else "cv_only" if c else "unchanged"


def comparison_row(subject, entry, baseline):
    run3 = [run["final_val_ba"] for run in entry["run3_runs"]]
    cv = [run["final_val_ba"] for run in entry["cv_runs"]]
    old_run3 = float(np.mean([run["final_val_ba"] for run in baseline["run3_runs"]]))
    old_cv = float(np.mean([run["final_val_ba"] for run in baseline["cv_runs"]]))
    run3_delta, cv_delta = float(np.mean(run3) - old_run3), float(np.mean(cv) - old_cv)
    return {"subject": subject, "original_train_n": baseline["run3_runs"][0]["train_n"],
            "augmented_train_n": entry["run3_runs"][0]["train_n"], "Run3_n": entry["run3_runs"][0]["val_n"],
            "baseline_mean_run3_ba": old_run3, "mean_run3_ba": float(np.mean(run3)),
            "std_run3_ba": float(np.std(run3, ddof=1)), "delta_run3_vs_A": run3_delta,
            "baseline_cv_mean_ba": old_cv, "cv_mean_ba": float(np.mean(cv)), "delta_cv_vs_A": cv_delta,
            "change_direction": direction(run3_delta, cv_delta),
            "run3_gain_gt_0_04": run3_delta > .04 + 1e-12,
            "run3_drop_gt_0_04": run3_delta < -.04 - 1e-12,
            **{f"seed{run['seed']}_ba": run["final_val_ba"] for run in entry["run3_runs"]},
            **{f"cv_fold{run['fold']}_ba": run["final_val_ba"] for run in entry["cv_runs"]}}


def distribution_table(frame):
    rows = []
    for label, rcol, ccol in (("A_5s", "baseline_mean_run3_ba", "baseline_cv_mean_ba"),
                              ("overlap_3s_train_5s_eval", "mean_run3_ba", "cv_mean_ba")):
        row = {"protocol": label, "subjects": len(frame)}
        for metric, column in (("run3", rcol), ("cv", ccol)):
            values = frame[column].to_numpy()
            row.update({f"{metric}_min": float(values.min()), f"{metric}_median": float(np.median(values)),
                        f"{metric}_max": float(values.max())})
        rows.append(row)
    for row in rows:
        for metric in ("run3", "cv"):
            for statistic in ("min", "median", "max"):
                key = f"{metric}_{statistic}"
                row[f"delta_{key}_vs_A"] = row[key] - rows[0][key]
    return pd.DataFrame(rows)


def check_case(result, reference):
    expected_counts = (np.asarray(reference["train_label_counts"]) * 3).tolist()
    if result["seed"] != reference["seed"] or result["initial_state_sha256"] != reference["initial_state_sha256"]:
        raise RuntimeError("Seed or complete model initialization changed.")
    if result["epochs"] != 100 or result["train_n"] != 3 * reference["train_n"] or result["train_label_counts"] != expected_counts:
        raise RuntimeError("Augmentation count or labels differ from the specified 3x treatment.")
    if result["val_n"] != reference["val_n"] or result["val_label_counts"] != reference["val_label_counts"]:
        raise RuntimeError("Validation trials or labels changed.")
    if result["train_points"] != 750 or result["val_points"] != 1250 or result["parameter_count"] != 2482:
        raise RuntimeError("Unexpected input lengths or trainable parameter count.")
    if not result["all_losses_finite"] or len(result["history"]) != 100:
        raise FloatingPointError("Incomplete/non-finite training history.")


def baseline_probe(subject, full_data, baseline, output_dir):
    directory = output_dir / "compatibility"
    result = train_case(subject, full_data, 42, "full1250_prefix_probe", directory, epochs=2)
    reference = baseline["run3_runs"][0]
    checks = {"initial_state_equal": result["initial_state_sha256"] == reference["initial_state_sha256"],
              "two_epoch_losses_bitwise_equal": [row["train_loss"] for row in result["history"]] ==
                                                [row["train_loss"] for row in reference["history"][:2]],
              "two_epoch_val_BAs_equal": [row["val_ba"] for row in result["history"]] ==
                                          [row["val_ba"] for row in reference["history"][:2]],
              "unchanged_parameter_count": result["parameter_count"] == 2482}
    _save_json(directory / "verification.json", checks)
    if not all(checks.values()):
        raise RuntimeError(f"Unaugmented 1250-point compatibility failed: {checks}")
    print("UNMODIFIED 1250-POINT TRAINING PREFIX:", checks, flush=True)
    return checks


def run_subject(subject, output_dir, common_hash, resume=False, probe=False):
    raw, full, provenance, baseline = load_logged(subject, output_dir)
    X, y, X_val, y_val = raw
    full_X, full_val = full
    if probe:
        baseline_probe(subject, (full_X, y, full_val, y_val), baseline, output_dir)
    augmented, labels, parents, starts = augment_training_trials(X, y)
    expected_n = 225 if subject == "S006" else 150 if subject == "S007" else 300
    if len(labels) != expected_n:
        raise RuntimeError(f"{subject}: augmentation size {len(labels)} != {expected_n}.")
    print(f"AUGMENTED SAMPLE COUNTS {subject}: originals={len(y)} -> train={len(labels)}, "
          f"train_shape={augmented.shape}, labels={np.bincount(labels, minlength=2).tolist()}, "
          f"Run3_shape={full_val.shape}; validation not augmented", flush=True)
    entry = {"subject": subject, "common_protocol_sha256": common_hash, "raw_provenance": provenance,
             "run3_augmented_array_sha256": array_hash(augmented), "run3_augmented_label_sha256": array_hash(labels),
             "run3_train_parent_ids": parents.tolist(), "run3_train_crop_starts": starts.tolist(),
             "run3_runs": [], "cv_runs": [], "complete": False}
    path = output_dir / f"{subject}.json"
    if resume and path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if any(cached[key] != entry[key] for key in ("common_protocol_sha256", "raw_provenance", "run3_augmented_array_sha256", "run3_augmented_label_sha256")):
            raise RuntimeError("Cached data or protocol changed.")
        entry = cached
    for number, seed in enumerate(DEFAULT_SEEDS):
        if number < len(entry["run3_runs"]):
            result = entry["run3_runs"][number]
        else:
            result = train_case(subject, (augmented, labels, full_val, y_val), seed, f"overlap_seed{seed}", output_dir)
            entry["run3_runs"].append(result)
        check_case(result, baseline["run3_runs"][number])
        _save_json(path, entry)
        print(f"FINAL {subject} seed={seed}: Run3_BA={result['final_val_ba']:.8f}, all_finite=True", flush=True)
    for number, (train, heldout) in enumerate(cv_folds(len(y))):
        reference = baseline["cv_runs"][number]
        if train.tolist() != reference["train_indices"] or heldout.tolist() != reference["val_indices"]:
            raise RuntimeError("CV original-trial fold membership changed.")
        train_X, train_y, parent_ids, crop_starts = augment_training_trials(X[train], y[train], train)
        val_X = preprocess_full_trials(X[heldout])
        if not np.array_equal(val_X, full_X[heldout]) or set(parent_ids) & set(heldout):
            raise RuntimeError("Validation preprocessing changed or overlapping crops leaked across folds.")
        print(f"CV ORIGINAL-TRIAL SPLIT {subject} fold={number+1}: train_original={len(train)} -> "
              f"train_crops={len(train_y)}, heldout={len(heldout)}x1250, parent_overlap=0; Run3 excluded", flush=True)
        if number < len(entry["cv_runs"]):
            result = entry["cv_runs"][number]
        else:
            result = train_case(subject, (train_X, train_y, val_X, y[heldout]), 42, f"overlap_cv{number+1}", output_dir)
            result.update(fold=number+1, train_indices=train.tolist(), val_indices=heldout.tolist(),
                          augmented_parent_ids=parent_ids.tolist(), crop_start_samples=crop_starts.tolist(),
                          train_input_sha256=array_hash(train_X), parent_trial_overlap=0)
            entry["cv_runs"].append(result)
        check_case(result, reference)
        _save_json(path, entry)
        print(f"FINAL {subject} CV fold={number+1}: BA={result['final_val_ba']:.8f}, parent_overlap=0, all_finite=True", flush=True)
    entry["complete"] = True
    _save_json(path, entry)
    return entry, comparison_row(subject, entry, baseline)


def run(output_dir, resume=False):
    started = time.perf_counter()
    _prepare_runtime()
    protected = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in CORE_FILES}
    subjects = discover_subjects(ROOT / "Training set")
    if len(subjects) != 17:
        raise RuntimeError("Expected the verified 17-subject cohort.")
    configuration = {**protocol_config(), "seeds": list(DEFAULT_SEEDS), "epochs": 100, "n_folds": 5,
                     "filter_band": [8, 30], "augmentation": {"raw_trial_points": 1250, "crop_points": 750,
                        "stride_points": 250, "starts": [0, 250, 500], "crops_per_trial": 3,
                        "filter_each_crop_independently": True, "training_only": True,
                        "CV_split_unit": "original trial, before cropping"},
                     "length_adapter": "no-parameter adaptive_avg_pool2d: short features 23->39; 1250 path unchanged",
                     "unchanged_trainable_parameters": 2482, "optimizer_step_budget": "100 epochs; 3x samples, more updates",
                     "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
                     "core_source_sha256": protected, "subjects": subjects,
                     "change_threshold": .04, "floating_comparison_tolerance": 1e-12}
    fingerprint = hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()
    _save_json(output_dir / "configuration.json", configuration)
    print("OVERLAP AUGMENTATION PROTOCOL\n" + json.dumps(configuration, indent=2), flush=True)
    rows, runs = [], []
    for number, subject in enumerate(subjects, 1):
        print(f"\nOVERLAP SUBJECT {number}/17: {subject}", flush=True)
        entry, row = run_subject(subject, output_dir, fingerprint, resume=resume, probe=number == 1)
        rows.append(row)
        runs.extend(entry["run3_runs"] + entry["cv_runs"])
        pd.DataFrame(rows).to_csv(output_dir / "comparison.csv", index=False, encoding="utf-8-sig")
        print("COMPLETED SUBJECT:", json.dumps(row), flush=True)
    frame = pd.DataFrame(rows)
    summary = distribution_table(frame)
    summary.to_csv(output_dir / "summary.csv", index=False, encoding="utf-8-sig")
    counts = frame[["subject", "original_train_n", "augmented_train_n", "Run3_n"]]
    counts.to_csv(output_dir / "sample_counts.csv", index=False, encoding="utf-8-sig")
    groups = {"Run3_gain_gt_0_04": frame.loc[frame["run3_gain_gt_0_04"], "subject"].tolist(),
              "Run3_drop_gt_0_04": frame.loc[frame["run3_drop_gt_0_04"], "subject"].tolist(),
              **{label: frame.loc[frame["change_direction"] == label, "subject"].tolist()
                 for label in ("both_up", "both_down", "opposite", "run3_only", "cv_only", "unchanged")}}
    _save_json(output_dir / "change_groups.json", groups)
    losses = [record["train_loss"] for result in runs for record in result["history"]]
    unchanged = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest for name, digest in protected.items()}
    verification = {"completed_subjects": len(frame), "completed_seed_runs": len(frame)*5,
                    "completed_CV_folds": len(frame)*5, "epoch_losses": len(losses),
                    "all_losses_finite": bool(np.isfinite(losses).all()),
                    "all_metrics_finite": bool(np.isfinite(frame[["mean_run3_ba", "std_run3_ba", "cv_mean_ba", "delta_run3_vs_A", "delta_cv_vs_A"]].to_numpy()).all()),
                    "all_initializations_match_baseline": True, "all_original_trial_CV_folds_match_baseline": True,
                    "all_full_window_preprocessing_matches_baseline": True, "parent_trial_overlap_in_CV": 0,
                    "protected_files_unchanged": unchanged, "elapsed_seconds": time.perf_counter() - started}
    if len(frame) != 17 or len(runs) != 170 or len(losses) != 17000 or not verification["all_losses_finite"] or not verification["all_metrics_finite"] or not all(unchanged.values()):
        raise RuntimeError(f"Completion invariant failed: {verification}")
    _save_json(output_dir / "verification.json", verification)
    columns = ["subject", "original_train_n", "augmented_train_n", "baseline_mean_run3_ba", "mean_run3_ba",
               "delta_run3_vs_A", "baseline_cv_mean_ba", "cv_mean_ba", "delta_cv_vs_A", "change_direction"]
    print("\nALL SUBJECTS COMPARISON\n" + frame[columns].to_string(index=False), flush=True)
    print("\nDISTRIBUTIONS AND DIFFERENCES VS A\n" + summary.to_string(index=False), flush=True)
    print("\nCHANGE GROUPS\n" + json.dumps(groups, indent=2), flush=True)
    print("\nVERIFICATION\n" + json.dumps(verification, indent=2), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/overlap_augmentation")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    console = sys.stdout
    with (args.output_dir / "console.log").open("a" if args.resume else "w", encoding="utf-8") as handle:
        sys.stdout = Transcript(console, handle)
        try:
            return run(args.output_dir.resolve(), resume=args.resume)
        finally:
            sys.stdout = console


if __name__ == "__main__":
    raise SystemExit(main())
