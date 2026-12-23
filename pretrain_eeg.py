"""Scheme A: all training-directory trials, unlabeled EEGNet SimCLR pretraining."""

import argparse
import contextlib
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from benchmark_training import ReplaySampler, state_fingerprint
from bench_dl_input import array_hash
from data_utils import EEG_CHANNELS
from diagnose_training import epoch_orders, seed_run
from evaluate import ROOT, _prepare_runtime, _save_json
from preprocess_v2 import preprocess_variant
from run_evaluation import Transcript
from ssl_protocol import INPUT, OUTPUT, VERSION, encoder_path, protocol
from ssl_utils import ContrastiveEEG, augment_view, make_band_bank, nt_xent
from test_model import require_finite


PROTECTED = ("model.py", "preprocess.py", "data_utils.py", "preprocess_v2.py", "bench_dl_input.py",
             "ssl_utils.py", "ssl_protocol.py", "pretrain_eeg.py")


def load_unlabeled_pool():
    """Use marker identities only as cue locations, never create class targets."""
    parts, records = [], []
    for path in sorted((ROOT / "Training set").glob("S*-00[123]_eeg.csv")):
        df = pd.read_csv(path, usecols=[*EEG_CHANNELS, "Marker_val"])
        markers = df["Marker_val"]
        onsets = df.index[markers.isin(["trial_start", "trail_start"])]
        trials, rows = [], []
        for onset in onsets:
            cue = markers.iloc[onset + 1:onset + 1001].first_valid_index()
            if cue is None or markers.iloc[cue] not in ("rest", "move"):
                print(f"Warning {path.name}: onset {onset} has no accepted cue marker; skip.", flush=True)
                continue
            start, stop = int(cue - 500), int(cue + 1250)
            if start < 0 or stop > len(df):
                print(f"Warning {path.name}: incomplete window [{start},{stop}); skip.", flush=True)
                continue
            trials.append(df.loc[:, list(EEG_CHANNELS)].iloc[start:stop].to_numpy(np.float32).T)
            rows.append({"onset": int(onset), "cue": int(cue), "start": start, "stop": stop})
        raw = np.stack(trials)
        X = preprocess_variant(raw, INPUT)
        parts.append(X)
        records.append({"file": path.name, "subject": path.name[:4], "run": int(path.name[5:8]),
                        "n": len(X), "rows": rows, "csv_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "V6_input_sha256": array_hash(X)})
        print(f"UNLABELED {path.name}: shape={X.shape}, finite={np.isfinite(X).all()}, class_targets=None", flush=True)
    X = np.concatenate(parts)
    assert X.shape == (1795, 8, 1750) and len(records) == 50
    assert len({record["subject"] for record in records}) == 17
    assert sum(r["n"] for r in records if r["run"] == 3) == 170
    manifest = {"files": records, "shape": list(X.shape), "input_sha256": array_hash(X),
                "class_targets_created": False, "class_targets_used": False, "test_files_read": [],
                "Run3_labels_used": False, "cue_marker_identity": "rest/move treated identically as cue location"}
    destination = OUTPUT / "pretrain_manifest.json"
    if destination.exists():
        assert json.loads(destination.read_text(encoding="utf-8")) == manifest
    else:
        _save_json(destination, manifest)
    print(f"PRETRAIN POOL {X.shape}; no targets, 50 CSV, 17 subjects; test files=0", flush=True)
    return X, manifest


def run_pretraining(seed):
    configuration = protocol(seed)
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in PROTECTED}
    if encoder_path(seed).exists():
        saved = torch.load(encoder_path(seed), map_location="cpu", weights_only=True)
        assert saved["protocol"] == configuration and saved["source_sha256"] == hashes
        assert saved["epochs"] == 200 and len(saved["history"]) == 200
        print("Pretraining already complete; no extra updates.", flush=True)
        return
    X, manifest = load_unlabeled_pool()
    pool_hash = manifest["input_sha256"]
    seed_run(seed)
    model = ContrastiveEEG().cuda()
    encoder_count = sum(p.numel() for p in model.encoder.parameters())
    total_count = sum(p.numel() for p in model.parameters())
    assert encoder_count == 1232 and total_count == 194128
    bank = make_band_bank(X).cuda()
    sampler = ReplaySampler(epoch_orders(len(X), 200, seed=seed))
    loader = DataLoader(torch.arange(len(X)), batch_size=128, sampler=sampler, num_workers=0, pin_memory=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    checkpoint = OUTPUT / "checkpoints" / f"pretrain_seed{seed}_last.pt"
    history = []
    seed_run(seed)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        assert saved["protocol"] == configuration and saved["pool_sha256"] == pool_hash
        assert saved["source_sha256"] == hashes
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        torch.set_rng_state(saved["CPU_RNG"])
        torch.cuda.set_rng_state(saved["CUDA_RNG"])
        print(f"Resume pretraining at epoch {len(history)+1}, with restored optimizer/RNG.", flush=True)
    print(f"PRETRAIN seed={seed}, encoder={encoder_count}, encoder+projector={total_count}, bank={tuple(bank.shape)}, "
          f"steps/epoch={len(loader)}, last_batch={len(X)%128}; labels=None", flush=True)
    started = time.perf_counter()
    for epoch in range(len(history) + 1, 201):
        sampler.epoch = epoch - 1
        model.train()
        total_loss, n_seen, batch_losses = 0., 0, []
        tick = time.perf_counter()
        for indices in loader:
            indices = indices.cuda(non_blocking=True)
            first, second = augment_view(bank, indices), augment_view(bank, indices)
            optimizer.zero_grad(set_to_none=True)
            projected = model(torch.cat((first, second)))
            loss = nt_xent(projected[:len(indices)], projected[len(indices):], temperature=.5)
            require_finite((first, second, projected, loss), "SSL views/features/loss")
            loss.backward()
            require_finite((p.grad for p in model.parameters()), "SSL gradients")
            optimizer.step()
            model.apply_max_norm()
            require_finite(model.parameters(), "SSL updated weights")
            require_finite(model.buffers(), "SSL BN buffers")
            value = float(loss.detach())
            total_loss += value * len(indices)
            n_seen += len(indices)
            batch_losses.append(value)
        assert n_seen == 1795
        history.append({"epoch": epoch, "loss": total_loss/n_seen, "min_batch_loss": min(batch_losses),
                        "max_batch_loss": max(batch_losses), "n_examples": n_seen, "steps": len(loader),
                        "seconds": time.perf_counter()-tick})
        if epoch == 1 or epoch % 10 == 0:
            print(f"PRETRAIN epoch {epoch}/200: NT-Xent={history[-1]['loss']:.8f}, "
                  f"batch_min/max={min(batch_losses):.6f}/{max(batch_losses):.6f}, finite=True", flush=True)
            pd.DataFrame(history).to_csv(OUTPUT / f"pretrain_loss_seed{seed}.csv", index=False, encoding="utf-8-sig")
        if epoch % 20 == 0:
            torch.save({"protocol": configuration, "pool_sha256": pool_hash, "source_sha256": hashes,
                        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "history": history,
                        "CPU_RNG": torch.get_rng_state(), "CUDA_RNG": torch.cuda.get_rng_state()}, checkpoint)
    torch.cuda.synchronize()
    state = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
    saved = {"encoder_state": state, "encoder_sha256": state_fingerprint(state), "seed": seed, "epochs": 200,
             "encoder_parameters": encoder_count, "pretrain_parameters": total_count, "history": history,
             "seconds_this_invocation": time.perf_counter()-started, "protocol": configuration,
             "pool_sha256": pool_hash, "source_sha256": hashes, "labels_used": False, "test_files_read": []}
    torch.save(saved, encoder_path(seed))
    _save_json(OUTPUT / f"pretrain_summary_seed{seed}.json", {k:v for k,v in saved.items() if k != "encoder_state"})
    assert all(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == value for name,value in hashes.items())
    print(f"PRETRAIN COMPLETE seed{seed}: 200 epochs, all losses finite, encoder saved.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42,43), default=42)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "checkpoints").mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "console.log").open("a", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)), contextlib.redirect_stderr(Transcript(sys.stderr, handle)):
            _prepare_runtime()
            print("PRETRAIN CONFIG", protocol(args.seed), flush=True)
            print("RUNTIME", sys.executable, torch.__version__, torch.cuda.get_device_name(0), flush=True)
            run_pretraining(args.seed)


if __name__ == "__main__":
    main()
