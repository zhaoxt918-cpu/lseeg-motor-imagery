"""Load every discovered training subject and check train/val/test invariants."""

import argparse
import contextlib
import io
from pathlib import Path
import re

import numpy as np
import pandas as pd

from data_utils import load_subject, load_test


def discover_subjects(training_dir):
    """Discover subject IDs from actual run filenames instead of assuming 20 IDs."""
    subjects = set()
    for path in Path(training_dir).glob("*.csv"):
        match = re.fullmatch(r"(S\d{3})-\d{3}_eeg\.csv", path.name)
        if match:
            subjects.add(match.group(1))
    return sorted(subjects)


def check_subject(subject, training_dir, test_dir, verbose=False):
    """Report loader errors and all array invariants without stopping other subjects."""
    log = io.StringIO()
    arrays = {}
    errors = []
    with contextlib.redirect_stdout(log):
        try:
            values = load_subject(subject, data_dir=training_dir)
            arrays.update(zip(("X_train", "y_train", "X_val", "y_val"), values))
        except Exception as error:
            errors.append(f"load_subject: {type(error).__name__}: {error}")
        try:
            arrays["X_test"] = load_test(subject, data_dir=test_dir)
        except Exception as error:
            errors.append(f"load_test: {type(error).__name__}: {error}")
    if verbose:
        print(log.getvalue(), end="")
    else:
        for line in log.getvalue().splitlines():
            if line.startswith("Warning:") or "Loaded train Runs:" in line:
                print(line)
    for error in errors:
        print(f"Warning: {subject}: {error}")

    checks = {"all_loads_returned": len(arrays) == 5 and not errors}
    finite = {name: bool(np.isfinite(value).all()) for name, value in arrays.items()}
    checks["all_finite"] = len(finite) == 5 and all(finite.values())
    row = {"subject": subject}
    for split in ("train", "val"):
        X, y = arrays.get(f"X_{split}"), arrays.get(f"y_{split}")
        if X is None or y is None:
            print(f"{subject} {split}: arrays unavailable")
            checks[f"{split}_invariants"] = False
            continue
        counts = np.bincount(y, minlength=2)
        checks[f"{split}_invariants"] = (
            X.ndim == 3 and X.shape[1:] == (8, 1250)
            and X.dtype == np.float32 and y.dtype == np.int64
            and y.shape == (len(X),) and int(counts.sum()) == len(X)
            and set(np.unique(y)).issubset({0, 1}) and len(X) > 0
        )
        row.update({f"{split}_n": len(X), f"{split}_rest": int(counts[0]), f"{split}_move": int(counts[1])})
        print(f"{subject}: X_{split}.shape={X.shape}, y_{split}.shape={y.shape}, bincount={counts.tolist()}")
    X_test = arrays.get("X_test")
    checks["test_invariants"] = (
        X_test is not None and X_test.shape == (40, 8, 1250) and X_test.dtype == np.float32
    )
    if X_test is not None:
        row["test_n"] = len(X_test)
        print(f"{subject}: X_test.shape={X_test.shape}")
    print(f"{subject}: isfinite={finite}")
    print(f"{subject}: checks={checks}")
    row["all_finite"] = checks["all_finite"]
    row["all_checks"] = all(checks.values())
    return row


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, default=root / "Training set")
    parser.add_argument("--test-dir", type=Path, default=root / "Single subject test set")
    parser.add_argument("--verbose", action="store_true", help="Also print every loader/preprocessing stage.")
    args = parser.parse_args()
    subjects = discover_subjects(args.training_dir)
    print(f"Discovered {len(subjects)} subjects: {subjects}")
    rows = []
    for subject in subjects:
        print(f"\n--- {subject} ---")
        try:
            rows.append(check_subject(subject, args.training_dir, args.test_dir, args.verbose))
        except Exception as error:
            print(f"Warning: {subject}: {type(error).__name__}: {error}; continuing to next subject.")
            rows.append({"subject": subject, "all_finite": False, "all_checks": False})
    print("\nALL SUBJECTS SUMMARY")
    print(pd.DataFrame(rows).to_string(index=False))
    completed = len(rows)
    passed = sum(bool(row["all_checks"]) for row in rows)
    print(f"Completed: {completed}/{len(subjects)}; all invariants satisfied: {passed}/{len(subjects)}")
    return 0 if subjects and passed == len(subjects) else 1


if __name__ == "__main__":
    raise SystemExit(main())
