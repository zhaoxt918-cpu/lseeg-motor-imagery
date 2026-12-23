"""Verify corrected rerun provenance and saved states without rescoring Run3."""

import hashlib
import json

import numpy as np
import pandas as pd
import torch

from bench_dl_input import array_hash, load_training
from diagnose_training import cv_folds
from evaluate import ROOT, _save_json
from preprocess_v2 import preprocess_variant
from rerun_v6_audit import FIXED, OUTPUT, RERUNS
from test_load_all_subjects import discover_subjects


def main():
    torch.set_num_threads(4)
    original = json.loads((OUTPUT / "audit_evidence.json").read_text(encoding="utf-8"))["original_source_sha256"]
    unchanged = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == original[name]
                 for name in ("model.py", "preprocess.py", "data_utils.py")}
    assert all(unchanged.values())
    windows = pd.read_csv(OUTPUT / "trial_windows.csv")
    assert windows.start_minus_cue.eq(-500).all()
    assert windows.groupby("split").size().to_dict() == {"Run3": 170, "test": 680, "train": 1625}
    phases = [("inputs", "input_confirmation", ("V6", "V7"))]
    if (RERUNS / "architecture_runs/complete.json").exists():
        phases.append(("architectures", "architecture_runs", ("EEGNet", "EEGConformer")))
    runs, epochs, old_v4_matches, subjects_checked = 0, 0, [], []
    checkpoint_paths = set()
    for subject in discover_subjects(ROOT / "Training set"):
        _, raw, y, _ = load_training(subject)
        old = json.loads((ROOT / f"reports/dl_input_ablation/runs/{subject}_V4.json").read_text(encoding="utf-8"))
        assert array_hash(preprocess_variant(raw, "V4")) == old["fingerprint"]["X"]
        old_v4_matches.append(subject)
        fixed = {label: preprocess_variant(raw, config) for label, config in FIXED.items()}
        assert fixed["V6"].shape == (len(y), 8, 1750)
        for phase, folder, names in phases:
            for name in names:
                entry = json.loads((RERUNS / folder / f"{subject}_{name}.json").read_text(encoding="utf-8"))
                config = entry["fingerprint"]["config"]
                assert config["inputs"]["V6"]["initial_state"] == "steady"
                assert config["weight_decay"] == (0. if phase == "inputs" else .01)
                X = fixed[name if phase == "inputs" else "V6"]
                assert entry["fingerprint"]["X"] == array_hash(X)
                assert entry["fingerprint"]["y"] == array_hash(y)
                assert entry["complete"] and len(entry["folds"]) == 5
                for fold, (train, val) in zip(entry["folds"], cv_folds(len(y)), strict=True):
                    assert fold["train_indices"] == train.tolist() and fold["val_indices"] == val.tolist()
                    assert len(np.unique(y[val])) == 2
                for run in [*entry["folds"], entry["source"]]:
                    assert run["epochs"] == 100 and len(run["history"]) == 100 and run["seed"] == 42
                    assert [h["epoch"] for h in run["history"]] == list(range(1, 101))
                    assert np.isfinite([h["train_loss"] for h in run["history"]]).all()
                    assert run["weight_decay"] == config["weight_decay"]
                    path = RERUNS / run["checkpoint"]
                    assert path not in checkpoint_paths
                    checkpoint_paths.add(path)
                    saved = torch.load(path, map_location="cpu", weights_only=True)
                    assert saved["epochs"] == 100 and saved["seed"] == 42
                    assert all(bool(torch.isfinite(value).all()) for value in saved["last_state"].values())
                    count = sum(value.numel() for key, value in saved["last_state"].items()
                                if not key.endswith(("running_mean", "running_var", "num_batches_tracked")))
                    assert count == saved["parameter_count"] == run["parameter_count"]
                    assert count == (49642 if name == "EEGConformer" else 2482)
                    assert count < 100000
                    runs += 1
                    epochs += len(run["history"])
        subjects_checked.append(subject)
    result = {"protected_original_defaults_unchanged": unchanged, "all_window_offsets": -500,
              "window_counts": windows.groupby("split").size().to_dict(), "subjects": subjects_checked,
              "historical_V4_inputs_still_bitwise_identical": old_v4_matches,
              "all_corrected_input_and_label_hashes_match": True, "same_original_folds": True,
              "every_fold_validation_has_both_classes": True, "model_runs": runs, "finite_epoch_losses": epochs,
              "all_saved_states_finite": True, "Run3_rescored_during_verification": False,
              "checkpoints_unique": len(checkpoint_paths), "ATCNet_reruns": 0}
    _save_json(OUTPUT / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
