"""Frozen learnable FBCNet: random/contiguous CV, then final-source Run3 scoring."""

import argparse
import contextlib
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader

from benchmark_training import ReplaySampler, state_fingerprint
from bench_dl_input import array_hash, dataset, load_training, score
from diagnose_training import cv_folds, epoch_orders, seed_run
from evaluate import ROOT, _prepare_runtime, _save_json
from model_fbcnet import FBCNet
from multiview_utils import preprocess_view
from run_evaluation import Transcript
from run_time_block_cv import time_block_folds
from test_load_all_subjects import discover_subjects
from test_model import require_finite


OUTPUT = ROOT / "reports/fbcnet"
VERSION = "learnable4scale_FBCNet_V6_seed42_wd001_v1"
PROTECTED = ("model.py", "preprocess.py", "data_utils.py", "preprocess_v2.py", "bench_dl_input.py",
             "multiview_utils.py", "benchmark_training.py", "diagnose_training.py", "run_time_block_cv.py",
             "test_model.py", "model_fbcnet.py", "bench_fbcnet.py")


def protocol():
    return {"version": VERSION, "input": "V6 fixed: raw[-2,+5)s, CAR, forward6 Butterworth8-30Hz steady zi, per-trial/channel Z",
            "input_shape": [1, 8, 1750], "network_fixed_filter_bank": False,
            "V6_preprocessing_contains_fixed_bandpass": True, "CSP": False,
            "temporal_kernels": [16, 32, 64, 128], "temporal_channels": 8,
            "spatial_kernel": [8, 1], "spatial_channels": 8, "spatial_groups": 8,
            "conv_bias": True, "temporal_padding": "valid", "BN_eps": 1e-5, "BN_momentum": .1,
            "activation": "ELU", "variance_correction": 0, "variance_floor": 1e-6,
            "head_features": 32, "parameters": 2434, "EEGNet_parameters": 2482,
            "optimizer": "Adam", "lr": .001, "weight_decay": .001, "betas": [.9, .999], "eps": 1e-8,
            "batch_size": 16, "epochs": 100, "seed": 42, "loss": "CrossEntropyLoss",
            "class_weight": None, "dropout": None, "max_norm": None, "gradient_clipping": None,
            "scheduler": None, "early_stopping": False, "AMP": False, "reported_state": "final_epoch100",
            "random_cv": "KFold(5,shuffle=True,random_state=42)",
            "blocked_cv": "5 contiguous blocks in Run1 then Run2 order, other4 blocks train",
            "cv_data": "own Run1+Run2 only", "training_batch_shuffle": True,
            "primary_metric": "17-subject mean OOF time-block CV accuracy",
            "Run3_selection": False, "test_accessed": False,
            "gates": {"keep_for_ensemble_at_least": .78, "compare_if_above": .75,
                      "abandon_at_most": .75}}


def initialize():
    for folder in ("runs", "checkpoints", "predictions"):
        (OUTPUT / folder).mkdir(parents=True, exist_ok=True)
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in PROTECTED}
    record = {"protocol": protocol(), "protected_sha256": hashes}
    path = OUTPUT / "configuration.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == record
    else:
        staging = path.with_name("configuration_" + uuid.uuid4().hex + ".json")
        _save_json(staging, record)
        staging.replace(path)
    seed_run(42)
    model = FBCNet().cuda().eval()
    with torch.inference_mode():
        output = model(torch.randn(4, 1, 8, 1750, device="cuda"))
    count = sum(p.numel() for p in model.parameters())
    assert count == 2434 and count < 10000 and output.shape == (4, 2)
    require_finite((output,), "FBCNet random forward")
    print(f"MODEL: parameters={count}, EEGNet ratio={count/2482:.8f}, head=32, forward=(4,1,8,1750)->{tuple(output.shape)}", flush=True)
    print("FROZEN FBCNET PROTOCOL", protocol(), flush=True)
    print("RUNTIME", sys.executable, torch.__version__, torch.cuda.get_device_name(0), flush=True)
    del model
    return hashes


def train_epoch(model, loader, optimizer):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total, n = 0., 0
    for X, y in loader:
        X, y = X.cuda(non_blocking=True), y.cuda(non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(X)
        loss = criterion(logits, y)
        require_finite((logits, loss), "FBCNet forward/loss")
        loss.backward()
        require_finite((p.grad for p in model.parameters()), "FBCNet backward")
        optimizer.step()
        require_finite(model.parameters(), "FBCNet optimizer update")
        require_finite(model.buffers(), "FBCNet BatchNorm state")
        total += loss.detach().item() * len(y)
        n += len(y)
    return total / n


def train_case(subject, tag, X, y, validation):
    seed_run(42)
    model = FBCNet().cuda()
    initial = state_fingerprint(model.state_dict())
    sampler = ReplaySampler(epoch_orders(len(y), 100, seed=42))
    loader = DataLoader(dataset(X, y), batch_size=16, sampler=sampler, num_workers=0, pin_memory=True)
    heldout = dataset(*validation) if validation is not None else None
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.001)
    seed_run(42)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, history = time.perf_counter(), []
    print(f"TRAIN {subject} {tag}: X={X.shape}, labels={np.bincount(y,minlength=2).tolist()}, finite=True", flush=True)
    for epoch in range(1, 101):
        sampler.epoch = epoch - 1
        loss = train_epoch(model, loader, optimizer)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite FBCNet epoch loss.")
        item = {"epoch": epoch, "train_loss": loss}
        if epoch % 20 == 0:
            if heldout is not None:
                metrics = score(model, heldout)
                item.update(val_accuracy=metrics["accuracy"], val_ba=metrics["ba"])
            print(f"{subject} {tag} epoch{epoch}/100: loss={loss:.8f}; "
                  + (f"CV acc={metrics['accuracy']:.6f}, BA={metrics['ba']:.6f}" if heldout is not None else "Run3 not accessed")
                  + "; finite=True", flush=True)
        history.append(item)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    final = score(model, heldout) if heldout is not None else None
    if final is not None:
        final["auc"] = float(roc_auc_score(final["truth"], final["p_move"]))
    train_metrics = score(model, dataset(X, y))
    checkpoint = OUTPUT / "checkpoints" / f"{subject}_{tag}.pt"
    torch.save({"last_state": {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                "version": VERSION, "subject": subject, "tag": tag, "protocol": protocol(),
                "seed": 42, "epochs": 100, "parameter_count": 2434}, checkpoint)
    result = {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "seed": 42, "epochs": 100, "parameter_count": 2434, "train_n": len(y),
              "initial_state_sha256": initial, "history": history, "all_losses_finite": True,
              "seconds": elapsed, "peak_allocated_bytes": peak, "final_train_metrics": train_metrics}
    if final is not None:
        result["final_metrics"] = final
    print(f"FINISHED {subject} {tag}: first_loss={history[0]['train_loss']:.8f}, last_loss={history[-1]['train_loss']:.8f}, "
          f"train_acc={train_metrics['accuracy']:.6f}, seconds={elapsed:.3f}, peakMiB={peak/2**20:.1f}", flush=True)
    del model, optimizer, loader
    gc.collect()
    torch.cuda.empty_cache()
    return result


def entry_path(subject):
    return OUTPUT / "runs" / f"{subject}.json"


def run_subject(subject, *, pilot=False):
    _, raw, y, provenance = load_training(subject)
    X = preprocess_view(raw, "A")
    fingerprint = {"X": array_hash(X), "y": array_hash(y),
                   "csv_sha256": [p["csv_sha256"] for p in provenance]}
    old = json.loads((ROOT / "reports/multiview_ensemble/runs" / f"{subject}_A_seed42.json").read_text(encoding="utf-8"))
    assert fingerprint == old["fingerprint"]
    entry = {"subject": subject, "protocol": protocol(), "fingerprint": fingerprint,
             "shape": list(X.shape), "provenance": provenance, "blocked": [], "random": [], "source": None, "complete": False}
    path = entry_path(subject)
    if path.exists():
        entry = json.loads(path.read_text(encoding="utf-8"))
        assert entry["fingerprint"] == fingerprint and entry["protocol"] == protocol()
    for name, folds in (("blocked", time_block_folds(len(y))), ("random", cv_folds(len(y)))):
        if pilot and name != "blocked":
            continue
        for fold, (train, val) in enumerate(folds, 1):
            if pilot and fold > 1:
                break
            assert set(y[train]) == {0, 1} and set(y[val]) == {0, 1}
            print(f"SPLIT {subject} {name}{fold}: train_n={len(train)}, val_n={len(val)}, "
                  f"train_labels={np.bincount(y[train],minlength=2).tolist()}, "
                  f"val_labels={np.bincount(y[val],minlength=2).tolist()}", flush=True)
            if len(entry[name]) >= fold:
                cached = entry[name][fold - 1]
                assert cached["train_indices"] == train.tolist() and cached["val_indices"] == val.tolist()
                continue
            result = train_case(subject, f"{name}{fold}", X[train], y[train], (X[val], y[val]))
            result.update(fold=fold, train_indices=train.tolist(), val_indices=val.tolist())
            entry[name].append(result)
            _save_json(path, entry)
    if pilot:
        losses = [h["train_loss"] for h in entry["blocked"][0]["history"]]
        pilot_result = {"subject": subject, "parameters": 2434, "loss_first": losses[0], "loss_last": losses[-1],
                        "loss_first10_mean": float(np.mean(losses[:10])), "loss_last10_mean": float(np.mean(losses[-10:])),
                        "loss_decreased": bool(losses[-1] < losses[0] and np.mean(losses[-10:]) < np.mean(losses[:10])),
                        "all_losses_finite": bool(np.isfinite(losses).all()), "epochs": len(losses),
                        "seconds": entry["blocked"][0]["seconds"]}
        _save_json(OUTPUT / "pilot.json", pilot_result)
        print("S001 PILOT", pilot_result, flush=True)
        if not pilot_result["loss_decreased"]:
            raise RuntimeError("S001 pilot loss did not decrease; diagnose before full experiment.")
        return
    if entry["source"] is None:
        entry["source"] = train_case(subject, "source", X, y, None)
    entry["complete"] = True
    _save_json(path, entry)
    print(f"COMPLETE {subject}: blocked5 + random5 + source, Run3 not accessed.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subjects", nargs="+")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--initialize-only", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "console.log").open("a", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)), contextlib.redirect_stderr(Transcript(sys.stderr, handle)):
            _prepare_runtime()
            hashes = initialize()
            if args.initialize_only:
                return
            if not args.pilot:
                pilot = json.loads((OUTPUT / "pilot.json").read_text(encoding="utf-8"))
                assert pilot["loss_decreased"] and pilot["all_losses_finite"] and pilot["epochs"] == 100
            for subject in (["S001"] if args.pilot else args.subjects or discover_subjects(ROOT / "Training set")):
                run_subject(subject, pilot=args.pilot)
            assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == value for name, value in hashes.items())
            print("WORKER DONE: fixed configuration, protected sources unchanged, no Run3/test access.", flush=True)


if __name__ == "__main__":
    main()
