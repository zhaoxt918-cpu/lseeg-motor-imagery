"""Read-only checkpoint/metadata audit after both architecture phases finish."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bench_dl_architectures import OUTPUT, ROOT, ARCHITECTURES, make_model
from evaluate import _save_json


def main():
    parameters = {name: set(dict(make_model(name).named_parameters())) for name in ARCHITECTURES}
    expected = {"EEGNet": 2482, "EEGConformer": 49642, "ATCNet": 81190}
    all_paths, epoch_losses, timing_records = set(), 0, []
    baseline_entries = {}
    architecture_entries = []
    for phase, folder, n_entries, decay in (("inputs", "input_confirmation", 34, 0.),
                                            ("architectures", "architecture_runs", 51, .01)):
        directory = OUTPUT / folder
        configuration = json.loads((directory / "configuration.json").read_text(encoding="utf-8"))
        protocol = configuration["protocol"]
        assert protocol["weight_decay"] == decay and protocol["class_weights"] is None
        assert protocol["quota_correction"] is False and protocol["early_stopping"] is False
        for name, digest in configuration["protected_sha256"].items():
            assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
        if phase == "architectures":
            for name, digest in protocol["new_model_source_sha256"].items():
                assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
        entries = [json.loads(path.read_text(encoding="utf-8")) for path in directory.glob("S*.json")]
        assert len(entries) == n_entries
        freeze_time = (directory / "CV_frozen_before_Run3.json").stat().st_mtime
        for entry in entries:
            assert entry["complete"] and len(entry["folds"]) == 5
            assert len(entry["run3_metrics"]["truth"]) == 10 and set(entry["run3_metrics"]["truth"]) == {0,1}
            if phase == "inputs" and entry["label"] == "V6":
                baseline_entries[entry["subject"]] = entry
            if phase == "architectures":
                architecture_entries.append(entry)
                baseline = baseline_entries[entry["subject"]]
                assert entry["fingerprint"]["X"] == baseline["fingerprint"]["X"]
                assert entry["fingerprint"]["y"] == baseline["fingerprint"]["y"]
                for current, reference in zip(entry["folds"], baseline["folds"]):
                    assert current["train_indices"] == reference["train_indices"]
                    assert current["val_indices"] == reference["val_indices"]
            heldout = []
            for fold in entry["folds"]:
                assert not set(fold["train_indices"]) & set(fold["val_indices"])
                assert set(fold["final_metrics"]["truth"]) == {0,1}
                heldout.extend(fold["val_indices"])
            assert sorted(heldout) == list(range(entry["source"]["train_n"]))
            architecture = "EEGNet" if phase == "inputs" else entry["label"]
            for run in [*entry["folds"], entry["source"]]:
                assert run["epochs"] == 100 and run["seed"] == 42 and run["weight_decay"] == decay
                assert [h["epoch"] for h in run["history"]] == list(range(1,101))
                assert np.isfinite([h["train_loss"] for h in run["history"]]).all()
                path = OUTPUT / run["checkpoint"]
                assert path not in all_paths and path.stat().st_mtime <= freeze_time
                all_paths.add(path)
                saved = torch.load(path, map_location="cpu", weights_only=True)
                assert saved["weight_decay"] == decay and saved["epochs"] == 100 and saved["seed"] == 42
                state = saved["last_state"]
                assert sum(state[name].numel() for name in parameters[architecture]) == expected[architecture]
                assert all(bool(torch.isfinite(value).all()) for value in state.values())
                head_keys = [name for name in state if name.endswith("classifier.weight")]
                assert all(float(state[name].norm(dim=1).max()) <= .250001 for name in head_keys)
                epoch_losses += 100
                if run["serial_S001_cv1_timing"]:
                    timing_records.append((entry["subject"], entry["label"]))
    assert len(all_paths) == 510 and epoch_losses == 51000
    assert set(timing_records) == {("S001", name) for name in ARCHITECTURES} and len(timing_records) == 3
    for name in ARCHITECTURES:
        hashes = {run["initial_state_sha256"] for entry in architecture_entries if entry["label"] == name
                  for run in [*entry["folds"], entry["source"]]}
        assert len(hashes) == 1
    summary = pd.read_csv(OUTPUT / "architecture_compare.csv")
    assert len(summary) == 3 and np.isfinite(summary.select_dtypes(include=[np.number]).to_numpy()).all()
    input_budget = json.loads((OUTPUT / "input_confirmation/complete.json").read_text(encoding="utf-8"))
    assert input_budget["phase_wall_seconds_from_first_configuration"] < 1800
    checks = {"input_runs": 204, "architecture_runs": 306, "unique_checkpoints": len(all_paths),
              "finite_epoch_losses": epoch_losses, "all_runs_full_100_epochs": True,
              "input_phase_under_30_minutes": True, "same_V6_arrays_and_folds_across_architectures": True,
              "EEGNet_fresh_wd001_not_old_wd0": True, "all_architectures_wd001": True,
              "parameter_counts": expected, "new_models_under_caps": True,
              "three_serial_timing_runs_reused": True, "source_files_unchanged": True,
              "no_class_weights_or_quota_correction": True}
    _save_json(OUTPUT / "verification.json", checks)
    print(json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
