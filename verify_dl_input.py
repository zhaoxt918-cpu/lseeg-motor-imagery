"""Verify saved ablation artifacts without retraining or Run3 inference."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from bench_dl_input import OUTPUT, create_model
from evaluate import _save_json


def main():
    entries = [json.loads(path.read_text(encoding="utf-8")) for path in sorted((OUTPUT / "runs").glob("*.json"))]
    frame = pd.read_csv(OUTPUT / "ablation.csv")
    capacity = pd.read_csv(OUTPUT / "capacity_B.csv")
    config = json.loads((OUTPUT / "configuration.json").read_text(encoding="utf-8"))
    freeze = json.loads((OUTPUT / "cv_selection_frozen_before_run3.json").read_text(encoding="utf-8"))
    assert len(entries) == 119 and len(frame) == 102 and len(capacity) == 17
    assert frame.groupby("subject").size().eq(6).all()
    assert frame["parameter_count"].eq(2482).all() and frame["head_features"].eq(624).all()
    assert capacity["parameter_count"].eq(2962).all() and capacity["head_features"].eq(864).all()
    assert np.isfinite(frame.select_dtypes(include=[np.number]).to_numpy()).all()
    assert set(record["variant"] for record in freeze["cv_summary"]) == {f"V{i}" for i in range(6)}
    assert freeze["best_variant"] == frame.groupby("variant")["cv_accuracy"].mean().idxmax()
    assert config["class_weights"] is None and config["quota_correction"] is False
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
               for path, digest in config["protected_sha256"].items())
    parameter_names = {name for name, value in create_model(1250, "fixed_head").named_parameters()}
    keys, epoch_count, reused = set(), 0, 0
    by_key = {(entry["subject"], entry["variant"]): entry for entry in entries}
    frozen_time = (OUTPUT / "cv_selection_frozen_before_run3.json").stat().st_mtime
    for entry in entries:
        assert entry["complete"] and len(entry["folds"]) == 5
        expected_count = 2962 if entry["variant"] == "B_V1" else 2482
        expected_head = 864 if entry["variant"] == "B_V1" else 624
        baseline = by_key[(entry["subject"], "V0")]
        assert entry["fingerprint"]["y"] == baseline["fingerprint"]["y"]
        if entry["variant"] == "B_V1":
            assert entry["fingerprint"]["X"] == by_key[(entry["subject"], "V1")]["fingerprint"]["X"]
        heldout = []
        for index, fold in enumerate(entry["folds"]):
            reference = baseline["folds"][index]
            assert fold["train_indices"] == reference["train_indices"] and fold["val_indices"] == reference["val_indices"]
            assert not set(fold["train_indices"]) & set(fold["val_indices"])
            assert set(fold["final_metrics"]["truth"]) == {0, 1}
            heldout.extend(fold["val_indices"])
        assert sorted(heldout) == list(range(entry["source"]["train_n"]))
        assert len(entry["run3_final_metrics"]["truth"]) == 10
        assert set(entry["run3_final_metrics"]["truth"]) == {0, 1}
        for result in [*entry["folds"], entry["source"]]:
            assert result["epochs"] == 100 and result["seed"] == 42 and result["all_losses_finite"]
            assert [row["epoch"] for row in result["history"]] == list(range(1, 101))
            assert np.isfinite([row["train_loss"] for row in result["history"]]).all()
            path = OUTPUT / result["checkpoint"]
            assert path not in keys and path.stat().st_mtime <= frozen_time
            keys.add(path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            state = saved["last_state"]
            assert saved["epochs"] == 100 and state["classifier.weight"].shape == (2, expected_head)
            assert sum(state[name].numel() for name in parameter_names) == expected_count
            assert all(bool(torch.isfinite(value).all()) for value in state.values())
            epoch_count += len(result["history"])
            reused += int(result["reused"])
    assert len(keys) == 714 and epoch_count == 71400 and reused == 102
    summary = frame.groupby("variant").agg(cv_median=("cv_accuracy", "median"), cv_mean=("cv_accuracy", "mean"),
              run3_accuracy_median=("run3_accuracy", "median"), run3_accuracy_mean=("run3_accuracy", "mean"))
    summary.to_csv(OUTPUT / "variant_summary.csv", encoding="utf-8-sig")
    checks = {"main_subject_variants": 102, "B_subject_variants": 17, "unique_checkpoints": 714,
              "epoch_losses_finite": epoch_count, "new_model_runs": len(keys) - reused, "reused_V0_runs": reused,
              "main_head624_params2482_all_verified": True, "B_head864_params2962_all_verified": True,
              "same_trial_folds_across_all_variants": True, "all_validation_sets_contain_both_classes": True,
              "CV_frozen_after_all_checkpoints_before_Run3": True, "existing_sources_unchanged": True,
              "class_weights": None, "quota_correction": False}
    _save_json(OUTPUT / "artifact_verification.json", checks)
    print(json.dumps(checks, ensure_ascii=False))
    print(summary.to_string())


if __name__ == "__main__":
    main()
