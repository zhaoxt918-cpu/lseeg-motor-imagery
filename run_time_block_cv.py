"""Only the validation split changes: five contiguous blocks, other blocks train."""

import argparse
import contextlib
import hashlib
import json
import sys
import uuid

import numpy as np
import pandas as pd

from bench_dl_input import array_hash, load_training
from evaluate import ROOT, _prepare_runtime, _save_json
from multiview_utils import VIEWS, preprocess_view
from run_evaluation import Transcript
from test_load_all_subjects import discover_subjects
import train_multiview as baseline


OUTPUT = ROOT / "reports/time_block_cv"
RANDOM_OUTPUT = ROOT / "reports/multiview_ensemble"
VERSION = "fixedV6_ABC_3seeds_contiguous5blocks_v1"
SEEDS = (42, 43, 44)
COMBINATIONS = ("A", "B", "C", "BC")
PROTECTED = (*baseline.PROTECTED, "run_time_block_cv.py")


def time_block_folds(n, n_splits=5):
    """Ordered held-out blocks; training is the ordered complement, not past-only."""
    if n_splits < 2 or n < n_splits:
        raise ValueError("At least two nonempty validation blocks are required.")
    indices = np.arange(n, dtype=np.int64)
    for val in np.array_split(indices, n_splits):
        train = indices[~np.isin(indices, val)]
        yield train, val


def protocol():
    record = baseline.protocol()
    record.update(version=VERSION,
                  folds="5 contiguous blocks in Run1 then Run2 trial order; train on the other four blocks",
                  source_protocol=str(RANDOM_OUTPUT / "configuration.json"),
                  training_implementation="unchanged train_multiview.train_case",
                  split_shuffle=False, training_batch_shuffle=True,
                  source_training=False, Run3_accessed=False, test_accessed=False)
    # These concern the previous submission, not this split-only experiment.
    for key in ("selection", "online", "test_move_ratio_target", "test_move_ratio_tuning"):
        record.pop(key)
    return record


def initialize():
    for name in ("runs", "checkpoints", "trial_blocks", "predictions"):
        (OUTPUT / name).mkdir(parents=True, exist_ok=True)
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in PROTECTED}
    record = {"protocol": protocol(), "protected_sha256": hashes}
    path = OUTPUT / "configuration.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == record
    else:
        staging = path.with_name("configuration_" + uuid.uuid4().hex + ".json")
        _save_json(staging, record)
        staging.replace(path)
    return hashes


def entry_path(subject, view, seed):
    return OUTPUT / "runs" / f"{subject}_{view}_seed{seed}.json"


def read_entry(subject, view, seed):
    return json.loads(entry_path(subject, view, seed).read_text(encoding="utf-8"))


def check_reference(subject, view, fingerprint):
    """Changing a split must not silently change preprocessing or CSV ordering."""
    for seed in SEEDS:
        old = json.loads((RANDOM_OUTPUT / "runs" / f"{subject}_{view}_seed{seed}.json").read_text(encoding="utf-8"))
        assert old["complete"] and old["fingerprint"] == fingerprint
        p = old["protocol"]
        for key in ("optimizer", "lr", "weight_decay", "epochs", "batch_size", "seeds", "views",
                    "parameters", "head_features", "early_stopping", "scheduler", "AMP",
                    "max_norm_spatial", "max_norm_head", "CAR", "bandpass", "zscore"):
            assert p[key] == protocol()[key], (subject, view, seed, key)


def record_blocks(subject, y, provenance):
    rows = []
    for run in provenance:
        for local, window in enumerate(run["window_rows"]):
            rows.append({"subject": subject, "trial_index": len(rows), "run": run["run"],
                         "run_trial_index": local, **window})
    assert len(rows) == len(y)
    folds = list(time_block_folds(len(y)))
    for block, (train, val) in enumerate(folds, 1):
        assert set(np.unique(y[train])) == {0, 1}, (subject, block, "training lacks a class")
        assert set(np.unique(y[val])) == {0, 1}, (subject, block, "validation lacks a class")
        for idx in val:
            rows[idx].update(block=block, label=int(y[idx]))
        print(f"BLOCK {subject} {block}: val={val[0]}..{val[-1]}, train_n={len(train)}, "
              f"val_n={len(val)}, train_labels={np.bincount(y[train], minlength=2).tolist()}, "
              f"val_labels={np.bincount(y[val], minlength=2).tolist()}", flush=True)
    pd.DataFrame(rows).to_csv(OUTPUT / "trial_blocks" / f"{subject}.csv", index=False, encoding="utf-8-sig")
    return folds


def run_subject(subject, *, pilot=False):
    short, long, y, provenance = load_training(subject)
    folds = record_blocks(subject, y, provenance)
    for view in VIEWS:
        X = preprocess_view(short if view == "C" else long, view)
        fingerprint = {"X": array_hash(X), "y": array_hash(y),
                       "csv_sha256": [p["csv_sha256"] for p in provenance]}
        check_reference(subject, view, fingerprint)
        for seed in ((42,) if pilot else SEEDS):
            path = entry_path(subject, view, seed)
            entry = {"subject": subject, "view": view, "seed": seed, "protocol": protocol(),
                     "fingerprint": fingerprint, "shape": list(X.shape), "folds": [], "complete": False}
            if path.exists():
                entry = read_entry(subject, view, seed)
                assert entry["fingerprint"] == fingerprint and entry["protocol"] == protocol()
            for block, (train, val) in enumerate(folds, 1):
                if pilot and block > 1:
                    break
                if len(entry["folds"]) >= block:
                    cached = entry["folds"][block - 1]
                    assert cached["train_indices"] == train.tolist() and cached["val_indices"] == val.tolist()
                    continue
                result = baseline.train_case(subject, view, seed, f"block{block}", X[train], y[train], (X[val], y[val]))
                result.update(block=block, train_indices=train.tolist(), val_indices=val.tolist())
                entry["folds"].append(result)
                _save_json(path, entry)
            if not pilot:
                entry["complete"] = True
                _save_json(path, entry)
            print(f"{'PILOT' if pilot else 'COMPLETE'} {subject} {view} seed{seed}: "
                  f"{len(entry['folds'])} blocks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--initialize-only", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "console.log").open("a", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)), contextlib.redirect_stderr(Transcript(sys.stderr, handle)):
            _prepare_runtime()
            hashes = initialize()
            # Process-local destinations only; the imported source/defaults are not edited.
            baseline.OUTPUT, baseline.VERSION = OUTPUT, VERSION
            print("FROZEN TIME-BLOCK PROTOCOL", protocol(), flush=True)
            print("PYTHON", sys.executable, flush=True)
            if args.initialize_only:
                return
            for subject in (["S001"] if args.pilot else args.subjects or discover_subjects(ROOT / "Training set")):
                run_subject(subject, pilot=args.pilot)
            assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value for name, value in hashes.items())
            print("WORKER DONE: only Run1+Run2, final epoch100, protected sources unchanged.", flush=True)


if __name__ == "__main__":
    main()
