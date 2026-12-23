"""Load labeled EEG runs and unlabeled test trials using verified cue markers."""

import argparse
from pathlib import Path
import re

import numpy as np
import pandas as pd

from preprocess import bandpass_filter, zscore_per_trial


EEG_CHANNELS = ("Fz", "C3", "Cz", "C4", "PO7", "Pz", "PO8", "Oz")
LABEL_MAP = {"rest": 0, "move": 1}
PROJECT_ROOT = Path(__file__).resolve().parent


def load_run(csv_path):
    """Read a run, report its inferred sampling rate, and select eight EEG columns."""
    df = pd.read_csv(csv_path)
    print(f"df.shape: {df.shape}")
    eeg_cols = list(EEG_CHANNELS)
    missing = [name for name in ("time", *EEG_CHANNELS, "Marker_val") if name not in df]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    time_steps = np.diff(df["time"].to_numpy(dtype=np.float64))
    if not len(time_steps) or not np.isfinite(time_steps).all() or (time_steps <= 0).any():
        raise ValueError("At least two finite, strictly increasing timestamps are required.")
    inferred_sfreq = 1.0 / np.median(time_steps)
    print(f"Inferred sfreq: {inferred_sfreq:.6f} Hz")
    print(f"EEG columns ({len(eeg_cols)}): {eeg_cols}")
    print(f"EEG shape: {df.loc[:, eeg_cols].shape}")
    counts = df["Marker_val"].value_counts().reindex(LABEL_MAP, fill_value=0)
    print(f"Raw label counts: {counts.to_dict()}")
    return df, eeg_cols


def extract_trials(df, eeg_cols, sfreq=250, win_sec=5.0):
    """Scan at most 1000 rows after each onset; start each window at its label row.

    Returns X as float32 (trials, channels, samples), y as int64 (trials,),
    and offsets as a list of label-row minus onset-row positions. Input rows
    must retain the zero-based, contiguous index produced by load_run().
    """
    eeg_cols = list(eeg_cols)
    if len(eeg_cols) != 8 or set(eeg_cols) != set(EEG_CHANNELS):
        raise ValueError(f"Use exactly these eight EEG channels: {list(EEG_CHANNELS)}")
    if not df.index.equals(pd.RangeIndex(len(df))):
        raise ValueError("Expected a zero-based, contiguous row index from load_run().")
    if not np.isfinite(sfreq) or not np.isfinite(win_sec) or sfreq <= 0 or win_sec <= 0:
        raise ValueError("sfreq and win_sec must be finite and positive.")
    n_times = int(win_sec * sfreq)
    if n_times < 1:
        raise ValueError("The extraction window must contain at least one sample.")
    missing = [name for name in (*eeg_cols, "Marker_val") if name not in df]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    markers = df["Marker_val"]
    onset_idx = df.index[markers.isin(["trial_start", "trail_start"])]
    eeg_positions = df.columns.get_indexer(eeg_cols)
    trials, labels, offsets = [], [], []
    print(f"Onset count: {len(onset_idx)}")
    print(f"Extraction sfreq: {sfreq} Hz; window: {win_sec} s ({n_times} samples)")

    for onset in onset_idx:
        # The bound is inclusive of onset+1000. Never search globally for a label.
        bounded_markers = markers.iloc[onset + 1 : onset + 1001]
        label_idx = bounded_markers.first_valid_index()
        if label_idx is None:
            print(f"Warning: onset index {onset}: no non-null marker in next 1000 rows; skipped.")
            continue
        label = markers.iloc[label_idx]
        if label not in LABEL_MAP:
            print(
                f"Warning: onset index {onset}: first non-null marker is "
                f"{label!r} at row {label_idx}, not rest/move; skipped."
            )
            continue

        stop = label_idx + n_times
        if stop > len(df):
            print(
                f"Warning: onset index {onset}: window [{label_idx}, {stop}) "
                f"exceeds {len(df)} rows; skipped."
            )
            continue
        trial = df.iloc[label_idx:stop, eeg_positions].to_numpy(dtype=np.float32).T
        trials.append(trial)
        labels.append(LABEL_MAP[label])
        offsets.append(int(label_idx - onset))

    X = np.stack(trials) if trials else np.empty((0, 8, n_times), dtype=np.float32)
    y = np.asarray(labels, dtype=np.int64)
    print(f"X.shape: {X.shape}; dtype: {X.dtype}")
    print(f"y.shape: {y.shape}; dtype: {y.dtype}")
    print(f"Label counts [rest, move]: {np.bincount(y, minlength=2).tolist()}")
    if offsets:
        print(
            f"Offsets (samples): min={min(offsets)}, "
            f"median={np.median(offsets):g}, max={max(offsets)}"
        )
    else:
        print("Offsets (samples): no valid trials")
    return X, y, offsets


def extract_test_trials(df, eeg_cols, sfreq=250, win_sec=5.0):
    """Return float32 cue windows without inventing labels for test trials.

    Search only the next 1000 rows after each literal trail_start, stopping
    before the next trial onset. Start each window at its first cue_start.
    """
    eeg_cols = list(eeg_cols)
    if len(eeg_cols) != 8 or set(eeg_cols) != set(EEG_CHANNELS):
        raise ValueError(f"Use exactly these eight EEG channels: {list(EEG_CHANNELS)}")
    if not df.index.equals(pd.RangeIndex(len(df))):
        raise ValueError("Expected a zero-based, contiguous row index from load_run().")
    if not np.isfinite(sfreq) or not np.isfinite(win_sec) or sfreq <= 0 or win_sec <= 0:
        raise ValueError("sfreq and win_sec must be finite and positive.")
    n_times = int(win_sec * sfreq)
    if n_times < 1:
        raise ValueError("The extraction window must contain at least one sample.")
    missing = [name for name in (*eeg_cols, "Marker_val") if name not in df]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    markers = df["Marker_val"]
    onsets = df.index[markers.eq("trail_start")]
    eeg_positions = df.columns.get_indexer(eeg_cols)
    trials = []
    print(f"Test onset count: {len(onsets)}")
    for position, onset in enumerate(onsets):
        next_onset = int(onsets[position + 1]) if position + 1 < len(onsets) else len(df)
        scan_stop = min(onset + 1001, next_onset)
        bounded = markers.iloc[onset + 1:scan_stop]
        cue_indices = bounded.index[bounded.eq("cue_start")]
        if cue_indices.empty:
            print(f"Warning: test onset index {onset}: no cue_start within next 1000 rows before next onset; skipped.")
            continue
        cue_idx = int(cue_indices[0])
        stop = cue_idx + n_times
        if stop > len(df):
            print(f"Warning: test onset index {onset}: window [{cue_idx}, {stop}) exceeds {len(df)} rows; skipped.")
            continue
        trials.append(df.iloc[cue_idx:stop, eeg_positions].to_numpy(dtype=np.float32).T)
    X = np.stack(trials) if trials else np.empty((0, 8, n_times), dtype=np.float32)
    _print_trial_summary("Test extraction", X)
    return X


def _print_trial_summary(stage, X, y=None):
    """Report shapes, labels, and finite values without requiring test labels."""
    finite = bool(np.isfinite(X).all())
    print(f"{stage}: X.shape={X.shape}, dtype={X.dtype}, isfinite={finite}")
    if y is None:
        print("y=None (class labels unavailable)")
    else:
        print(f"y.shape={y.shape}, dtype={y.dtype}, counts [rest, move]={np.bincount(y, minlength=2).tolist()}")
    if not finite:
        print(f"Warning: {stage}: non-finite EEG values are present.")


def _preprocess_trials(X, stage, y=None):
    """Filter and normalize each trial, reporting both processing stages."""
    filtered = bandpass_filter(X)
    _print_trial_summary(f"{stage} / bandpass", filtered, y)
    normalized = zscore_per_trial(filtered)
    _print_trial_summary(f"{stage} / zscore", normalized, y)
    return normalized


def _normalize_subject_id(subject_id):
    """Accept canonical subject IDs while preventing unintended file paths."""
    subject_id = str(subject_id).strip().upper()
    if not re.fullmatch(r"S\d{3}", subject_id):
        raise ValueError("subject_id must look like S001.")
    return subject_id


def _load_processed_run(csv_path, stage):
    """Load one available run, or report its read/extraction error and skip it."""
    if not csv_path.is_file():
        print(f"Warning: {stage}: missing file {csv_path.name}; skipped.")
        return None
    print(f"Loading {stage}: {csv_path.name}")
    try:
        df, eeg_cols = load_run(csv_path)
        X, y, _ = extract_trials(df, eeg_cols, sfreq=250, win_sec=5.0)
        X = _preprocess_trials(X, stage, y)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Warning: {stage}: {type(error).__name__}: {error}; skipped.")
        return None
    if not len(X):
        print(f"Warning: {stage}: no valid labeled trials were extracted.")
    return X, y


def load_subject(subject_id, data_dir=None):
    """Return processed Run1+available Run2 training data and separate Run3 validation.

    Returns X_train, y_train, X_val, y_val. Missing or unreadable runs are
    reported and skipped; an unavailable split has correctly shaped empty arrays.
    data_dir optionally overrides the Training set directory for inspection/tests.
    """
    subject_id = _normalize_subject_id(subject_id)
    data_dir = Path(data_dir) if data_dir is not None else PROJECT_ROOT / "Training set"
    training = []
    loaded_train, loaded_val, missing_runs, failed_runs = [], [], [], []
    validation = None
    for run in (1, 2, 3):
        csv_path = data_dir / f"{subject_id}-{run:03d}_eeg.csv"
        exists = csv_path.is_file()
        result = _load_processed_run(csv_path, f"{subject_id} Run {run}")
        if result is None:
            (failed_runs if exists else missing_runs).append(run)
            continue
        if run in (1, 2):
            training.append(result)
            loaded_train.append(run)
        else:
            validation = result
            loaded_val.append(run)

    if training:
        X_train = np.concatenate([result[0] for result in training], axis=0)
        y_train = np.concatenate([result[1] for result in training], axis=0)
    else:
        print(f"Warning: {subject_id}: no training runs could be loaded.")
        X_train = np.empty((0, 8, 1250), dtype=np.float32)
        y_train = np.empty(0, dtype=np.int64)
    if validation is None:
        print(f"Warning: {subject_id}: validation Run 3 is unavailable.")
        X_val = np.empty((0, 8, 1250), dtype=np.float32)
        y_val = np.empty(0, dtype=np.int64)
    else:
        X_val, y_val = validation
    print(
        f"[{subject_id}] Loaded train Runs: {loaded_train}; loaded val Runs: {loaded_val}; "
        f"missing Runs: {missing_runs}; failed Runs: {failed_runs}"
    )
    _print_trial_summary(f"{subject_id} / train", X_train, y_train)
    _print_trial_summary(f"{subject_id} / val", X_val, y_val)
    return X_train, y_train, X_val, y_val


def load_test(subject_id, data_dir=None):
    """Return processed, unlabeled test EEG; data_dir overrides the test directory."""
    subject_id = _normalize_subject_id(subject_id)
    data_dir = Path(data_dir) if data_dir is not None else PROJECT_ROOT / "Single subject test set"
    csv_path = data_dir / f"{subject_id}_test.csv"
    empty = np.empty((0, 8, 1250), dtype=np.float32)
    if not csv_path.is_file():
        print(f"Warning: {subject_id} test: missing file {csv_path.name}.")
        return empty
    print(f"Loading {subject_id} test: {csv_path.name}")
    try:
        df, eeg_cols = load_run(csv_path)
        X_test = extract_test_trials(df, eeg_cols, sfreq=250, win_sec=5.0)
        X_test = _preprocess_trials(X_test, f"{subject_id} / test")
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Warning: {subject_id} test: {type(error).__name__}: {error}; returning no trials.")
        return empty
    if len(X_test) != 40:
        print(f"Warning: {subject_id} test: extracted {len(X_test)} trials; observed files normally contain 40.")
    return X_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_csv = Path(__file__).resolve().parent / "Training set" / "S001-001_eeg.csv"
    parser.add_argument("csv", nargs="?", type=Path, default=default_csv)
    args = parser.parse_args()
    df, eeg_cols = load_run(args.csv)
    X, y, _ = extract_trials(df, eeg_cols)
    print(f"np.bincount(y): {np.bincount(y, minlength=2).tolist()}")
    print(f"np.isfinite(X).all(): {bool(np.isfinite(X).all())}")


if __name__ == "__main__":
    main()
