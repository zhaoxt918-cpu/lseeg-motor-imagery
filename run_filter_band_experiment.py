"""Compare three filter bands with the unchanged seeded EEGNet protocol."""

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

from data_utils import extract_trials, load_run, load_subject
from diagnose_training import cv_folds
from evaluate import DEFAULT_SEEDS, ROOT, _prepare_runtime, _save_json, _train_run, protocol_config
from preprocess import bandpass_filter, zscore_per_trial
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects


BANDS = {"A": (8.0, 30.0), "B": (4.0, 40.0), "C": (8.0, 15.0)}
EPOCHS = 100
CORE_FILES = ("model.py", "data_utils.py", "preprocess.py", "evaluate.py",
              "diagnose_training.py", "benchmark_training.py", "test_model.py", "run_filter_band_experiment.py")


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def describe(stage, X, y):
    if X.ndim != 3 or X.shape[1:] != (8, 1250) or y.shape != (len(X),) or not len(X):
        raise ValueError(f"{stage}: invalid shapes {X.shape}, {y.shape}.")
    if X.dtype != np.float32 or y.dtype != np.int64 or not np.isfinite(X).all():
        raise FloatingPointError(f"{stage}: invalid dtype or non-finite EEG.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"{stage}: expected both binary labels.")
    print(f"{stage}: shape={X.shape}, labels={np.bincount(y, minlength=2).tolist()}, isfinite=True", flush=True)


def load_subject_for_band(subject, low, high, training_dir=None):
    """Reuse raw extraction, then filter each Run's trials once and z-score.

    This adapter passes low/high explicitly without modifying the original
    loader's code or replacing any module globals. Run1+available Run2 train;
    Run3 is kept separate. Provenance records unfiltered trial and label hashes.
    """
    training_dir = Path(training_dir) if training_dir else ROOT / "Training set"
    training, validation, metadata = [], None, []
    for run in (1, 2, 3):
        path = training_dir / f"{subject}-{run:03d}_eeg.csv"
        if not path.is_file():
            if run == 2:
                print(f"Warning: {subject} Run2 missing; training uses available Run1.", flush=True)
                continue
            raise FileNotFoundError(path)
        df, channels = load_run(path)
        raw, labels, offsets = extract_trials(df, channels, sfreq=250, win_sec=5.0)
        describe(f"{subject} Run{run} raw", raw, labels)
        metadata.append({"run": run, "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "raw_trials_sha256": array_hash(raw), "labels_sha256": array_hash(labels),
                         "n_trials": len(labels), "label_counts": np.bincount(labels, minlength=2).tolist(),
                         "offsets": offsets})
        filtered = bandpass_filter(raw, low=low, high=high, fs=250, order=4)
        describe(f"{subject} Run{run} {low:g}-{high:g}Hz", filtered, labels)
        normalized = zscore_per_trial(filtered)
        describe(f"{subject} Run{run} zscore", normalized, labels)
        if array_hash(raw) != metadata[-1]["raw_trials_sha256"]:
            raise RuntimeError("Preprocessing modified raw trials.")
        if run in (1, 2):
            training.append((normalized, labels))
        else:
            validation = normalized, labels
    X_train = np.concatenate([item[0] for item in training])
    y_train = np.concatenate([item[1] for item in training])
    X_val, y_val = validation
    describe(f"{subject} train", X_train, y_train)
    describe(f"{subject} Run3", X_val, y_val)
    return (X_train, y_train, X_val, y_val), metadata


def load_logged(subject, band, directory):
    captured = io.StringIO()
    with contextlib.redirect_stdout(captured), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        data, metadata = load_subject_for_band(subject, *BANDS[band])
    with (directory / "loading.log").open("a", encoding="utf-8") as handle:
        handle.write(captured.getvalue())
        for warning in caught:
            handle.write(f"Warning: {warning.category.__name__}: {warning.message}\n")
    for line in captured.getvalue().splitlines():
        if line.startswith("Warning:") or f"{subject} train:" in line or f"{subject} Run3:" in line:
            print(line, flush=True)
    for warning in caught:
        print(f"Warning: {subject}: {warning.category.__name__}: {warning.message}", flush=True)
    if band == "A":
        with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            original = load_subject(subject)
        if not all(np.array_equal(new, old) for new, old in zip(data, original)):
            raise RuntimeError(f"{subject}: A preprocessing differs from the original loader.")
        print(f"A {subject}: all four arrays bitwise equal to original loader", flush=True)
    if len(data[3]) != 10:
        raise RuntimeError(f"{subject}: Run3 has {len(data[3])} trials, expected 10.")
    return data, metadata


def compare_run(current, reference, require_loss_match=False):
    """Check constants across bands, and complete reproduction for group A."""
    keys = ("seed", "epochs", "train_n", "val_n", "train_label_counts", "val_label_counts",
            "initial_state_sha256", "batch_orders_sha256")
    checks = {f"same_{key}": current[key] == reference[key] for key in keys}
    if "fold" in current:
        checks.update(same_train_indices=current["train_indices"] == reference["train_indices"],
                      same_val_indices=current["val_indices"] == reference["val_indices"])
    if require_loss_match:
        old = np.array([row["train_loss"] for row in reference["history"]])
        new = np.array([row["train_loss"] for row in current["history"]])
        checks.update(loss_curve_bitwise_equal=bool(np.array_equal(old, new)),
                      final_BA_equal=current["final_val_ba"] == reference["final_val_ba"],
                      predictions_equal=current["val_prediction_counts"] == reference["val_prediction_counts"])
    return checks


def best_groups(values, tolerance=1e-12):
    maximum = max(values.values())
    return "/".join(group for group, value in values.items() if abs(value - maximum) <= tolerance)


def comparison_tables(rows):
    """Return per-band distribution statistics and paired subject comparisons."""
    frame = pd.DataFrame(rows)
    summaries = []
    for group, (low, high) in BANDS.items():
        selected = frame.loc[frame["group"] == group]
        if selected.empty:
            continue
        row = {"group": group, "low_hz": low, "high_hz": high, "n_subjects": len(selected)}
        for metric in ("mean_run3_ba", "cv_mean_ba"):
            label = "run3" if metric == "mean_run3_ba" else "cv"
            values = selected[metric].to_numpy()
            row.update({f"{label}_min": float(values.min()), f"{label}_median": float(np.median(values)),
                        f"{label}_max": float(values.max())})
        summaries.append(row)
    baseline = summaries[0]
    for row in summaries:
        for label in ("run3", "cv"):
            for statistic in ("min", "median", "max"):
                key = f"{label}_{statistic}"
                row[f"delta_{key}_vs_A"] = row[key] - baseline[key]
    subjects = []
    for subject in sorted(frame["subject"].unique()):
        selected = frame.loc[frame["subject"] == subject].set_index("group")
        if set(selected.index) != set(BANDS):
            continue
        run3 = {group: float(selected.loc[group, "mean_run3_ba"]) for group in BANDS}
        cv = {group: float(selected.loc[group, "cv_mean_ba"]) for group in BANDS}
        row = {"subject": subject}
        for group in BANDS:
            row.update({f"{group}_run3_mean": run3[group], f"{group}_run3_std": float(selected.loc[group, "std_run3_ba"]),
                        f"{group}_cv_mean": cv[group]})
        for group in ("B", "C"):
            row.update({f"{group}_run3_delta_vs_A": run3[group] - run3["A"],
                        f"{group}_cv_delta_vs_A": cv[group] - cv["A"]})
        row.update(best_run3_group=best_groups(run3), best_run3_mean=max(run3.values()),
                   best_run3_delta_vs_A=max(run3.values()) - run3["A"],
                   best_cv_group=best_groups(cv), best_cv_mean=max(cv.values()),
                   best_cv_delta_vs_A=max(cv.values()) - cv["A"])
        subjects.append(row)
    return pd.DataFrame(summaries), pd.DataFrame(subjects)


def subject_row(group, entry):
    runs, folds = entry["run3_runs"], entry["cv_runs"]
    scores = [run["final_val_ba"] for run in runs]
    cv_scores = [run["final_val_ba"] for run in folds]
    return {"group": group, "low_hz": BANDS[group][0], "high_hz": BANDS[group][1], "subject": entry["subject"],
            "train_n": runs[0]["train_n"], "Run3_n": runs[0]["val_n"],
            **{f"seed{run['seed']}_ba": run["final_val_ba"] for run in runs},
            "mean_run3_ba": float(np.mean(scores)), "std_run3_ba": float(np.std(scores, ddof=1)),
            "min_run3_ba": min(scores), "max_run3_ba": max(scores),
            **{f"cv_fold{run['fold']}_ba": run["final_val_ba"] for run in folds},
            "cv_mean_ba": float(np.mean(cv_scores)), "cv_minus_run3": float(np.mean(cv_scores) - np.mean(scores))}


def run_subject(group, subject, output_dir, common_hash, resume=False):
    directory = output_dir / group
    directory.mkdir(parents=True, exist_ok=True)
    data, provenance = load_logged(subject, group, directory)
    data_hashes = [array_hash(value) for value in data]
    path = directory / f"{subject}.json"
    entry = {"subject": subject, "group": group, "filter_band": BANDS[group], "common_protocol_sha256": common_hash,
             "raw_provenance": provenance, "processed_array_sha256": data_hashes,
             "run3_runs": [], "cv_runs": [], "checks": [], "complete": False}
    if resume and path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["common_protocol_sha256"] != common_hash or cached["raw_provenance"] != provenance or cached["processed_array_sha256"] != data_hashes or cached["filter_band"] != list(BANDS[group]):
            raise RuntimeError(f"{group} {subject}: cached protocol or data changed.")
        entry = cached
    if group == "A":
        old_dir = ROOT / "reports/evaluation_protocol"
        run3_reference = json.loads((old_dir / f"{subject}_run3.json").read_text(encoding="utf-8"))["runs"]
        cv_reference = json.loads((old_dir / f"{subject}_cv.json").read_text(encoding="utf-8"))["folds"]
    else:
        control = json.loads((output_dir / "A" / f"{subject}.json").read_text(encoding="utf-8"))
        if control["raw_provenance"] != provenance:
            raise RuntimeError(f"{group} {subject}: raw trials differ from group A.")
        run3_reference, cv_reference = control["run3_runs"], control["cv_runs"]
    entry["checks"] = []
    for number, seed in enumerate(DEFAULT_SEEDS):
        if number < len(entry["run3_runs"]):
            result = entry["run3_runs"][number]
            print(f"RESUME {group} {subject} seed={seed}", flush=True)
        else:
            result = _train_run(subject, data, seed, EPOCHS, f"{group}_run3_seed{seed}", directory)
            entry["run3_runs"].append(result)
        checks = compare_run(result, run3_reference[number], require_loss_match=group == "A")
        if not all(checks.values()):
            raise RuntimeError(f"{group} {subject} seed{seed}: control check failed: {checks}")
        entry["checks"].append({"stage": "run3", "seed": seed, **checks})
        _save_json(path, entry)
        print(f"FINAL {group} {subject} seed={seed}: Run3_BA={result['final_val_ba']:.8f}; controls_match=True", flush=True)
    X, y, _, _ = data
    for number, (train, heldout) in enumerate(cv_folds(len(y))):
        if set(np.unique(y[train])) != {0, 1} or set(np.unique(y[heldout])) != {0, 1}:
            raise RuntimeError(f"{subject}: CV split missing a class.")
        if number < len(entry["cv_runs"]):
            result = entry["cv_runs"][number]
            print(f"RESUME {group} {subject} CV fold={number + 1}", flush=True)
        else:
            fold_data = X[train], y[train], X[heldout], y[heldout]
            result = _train_run(subject, fold_data, 42, EPOCHS, f"{group}_cv_fold{number+1}", directory)
            result.update(fold=number + 1, train_indices=train.tolist(), val_indices=heldout.tolist())
            entry["cv_runs"].append(result)
        checks = compare_run(result, cv_reference[number], require_loss_match=group == "A")
        if not all(checks.values()):
            raise RuntimeError(f"{group} {subject} CV{number+1}: control check failed: {checks}")
        entry["checks"].append({"stage": "cv", "fold": number + 1, **checks})
        _save_json(path, entry)
        print(f"FINAL {group} {subject} CV fold={number+1}: BA={result['final_val_ba']:.8f}; controls_match=True", flush=True)
    for result in entry["run3_runs"] + entry["cv_runs"]:
        if len(result["history"]) != EPOCHS or not result["all_finite"] or not np.isfinite([row["train_loss"] for row in result["history"]]).all() or not (directory / result["checkpoint"]).is_file():
            raise RuntimeError(f"{group} {subject}: incomplete or non-finite run.")
    entry["complete"] = True
    _save_json(path, entry)
    return entry


def run(output_dir, resume=False):
    started = time.perf_counter()
    _prepare_runtime()
    protected = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in CORE_FILES}
    subjects = discover_subjects(ROOT / "Training set")
    if len(subjects) != 17:
        raise RuntimeError(f"Expected the verified 17 subjects; found {subjects}.")
    common = {**protocol_config(), "seeds": list(DEFAULT_SEEDS), "epochs": EPOCHS, "n_folds": 5,
              "filter_fs": 250, "filter_order": 4, "filter_method": "butter b,a + filtfilt axis=-1",
              "subjects": subjects, "core_source_sha256": protected,
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(0), "cpu_threads": torch.get_num_threads()}
    common["preprocessing"] = "extract raw trials -> selected band -> per-trial/channel z-score"
    common_hash = hashlib.sha256(json.dumps(common, sort_keys=True).encode()).hexdigest()
    configuration = {"common": common, "common_protocol_sha256": common_hash, "bands": BANDS,
                     "control_A": "fresh runs; all losses/BA/init/shuffle/CV indices must exactly reproduce saved baseline",
                     "changed_variable": "filter low/high only", "best_group_metric": "final Run3 BA mean over 5 seeds; ties retained"}
    _save_json(output_dir / "configuration.json", configuration)
    print("FILTER-BAND EXPERIMENT CONFIGURATION\n" + json.dumps(configuration, indent=2), flush=True)
    rows, controls, losses = [], [], []
    for group in BANDS:
        for number, subject in enumerate(subjects, 1):
            print(f"\nBAND {group} {BANDS[group]} SUBJECT {number}/17: {subject}", flush=True)
            entry = run_subject(group, subject, output_dir, common_hash, resume=resume)
            row = subject_row(group, entry)
            rows.append(row)
            controls.extend({"group": group, "subject": subject, **check} for check in entry["checks"])
            losses.extend(record["train_loss"] for result in entry["run3_runs"] + entry["cv_runs"] for record in result["history"])
            pd.DataFrame(rows).to_csv(output_dir / "all_subjects.csv", index=False, encoding="utf-8-sig")
            print("COMPLETED BAND SUBJECT:", json.dumps(row), flush=True)
        print(f"\nBAND {group} COMPLETE: 17 subjects, 85 seed runs, 85 CV folds", flush=True)
    summary, comparisons = comparison_tables(rows)
    summary.to_csv(output_dir / "band_summary.csv", index=False, encoding="utf-8-sig")
    comparisons.to_csv(output_dir / "subject_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(controls).to_csv(output_dir / "control_checks.csv", index=False, encoding="utf-8-sig")
    unchanged = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest for name, digest in protected.items()}
    verification = {"completed_band_subjects": len(rows), "completed_seed_runs": 3 * 17 * 5,
                    "completed_CV_folds": 3 * 17 * 5, "epoch_losses": len(losses),
                    "all_losses_finite": bool(np.isfinite(losses).all()),
                    "all_control_checks_passed": all(all(value for key, value in check.items() if key not in ("group", "subject", "stage", "seed", "fold")) for check in controls),
                    "protected_files_unchanged": unchanged, "A_arrays_match_original_loader": True,
                    "A_matches_previous_runs": sum(check["group"] == "A" for check in controls),
                    "B_C_matched_control_runs": sum(check["group"] != "A" for check in controls),
                    "elapsed_seconds": time.perf_counter() - started}
    if len(rows) != 51 or len(losses) != 51000 or not verification["all_losses_finite"] or not verification["all_control_checks_passed"] or not all(unchanged.values()):
        raise RuntimeError(f"Completion invariant failed: {verification}")
    _save_json(output_dir / "verification.json", verification)
    print("\nBAND DISTRIBUTIONS AND DIFFERENCES VS A\n" + summary.to_string(index=False), flush=True)
    print("\nSUBJECT RUN3 COMPARISON\n" + comparisons[["subject", "A_run3_mean", "B_run3_mean", "C_run3_mean",
          "B_run3_delta_vs_A", "C_run3_delta_vs_A", "best_run3_group", "best_run3_delta_vs_A"]].to_string(index=False), flush=True)
    print("\nSUBJECT CV COMPARISON\n" + comparisons[["subject", "A_cv_mean", "B_cv_mean", "C_cv_mean",
          "B_cv_delta_vs_A", "C_cv_delta_vs_A", "best_cv_group", "best_cv_delta_vs_A"]].to_string(index=False), flush=True)
    print("\nVERIFICATION\n" + json.dumps(verification, indent=2), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/filter_band_experiment")
    parser.add_argument("--resume", action="store_true", help="Reuse only completed runs of this experiment with matching code/data hashes.")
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
