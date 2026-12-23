"""Read-only, ordered V6 input audit. No source pipeline defaults are changed."""

import contextlib
import hashlib
import inspect
import json
import sys

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, sosfilt, sosfilt_zi, welch
from torch.utils.data import DataLoader

from benchmark_training import ReplaySampler
from bench_dl_input import FixedHeadWindowEEGNet, dataset, load_training, score
from data_utils import EEG_CHANNELS, load_run
from diagnose_training import epoch_orders, seed_run
from evaluate import ROOT, _prepare_runtime, _save_json
import preprocess_v2 as p
from run_cross_run_validation import markdown_table
from run_evaluation import Transcript
from test_model import train_one_epoch


OUTPUT = ROOT / "reports/v6_input_audit"
V6 = p.InputVariant(2., car=True, forward=True)


def summary(X, reference=None):
    frequencies, density = welch(X.astype(np.float64), fs=250, nperseg=500, axis=-1)
    band = (frequencies >= 8) & (frequencies <= 30)
    return {"shape": str(X.shape), "mean": float(X.mean()), "std": float(X.std()),
            "min": float(X.min()), "max": float(X.max()),
            "pearson_vs_V2": float(np.corrcoef(X.ravel(), reference.ravel())[0, 1]) if reference is not None else None,
            "power_8_30_fraction": float(density[..., band].sum() / density.sum()),
            "rms_first_250": float(np.sqrt(np.mean(X[..., :250] ** 2))),
            "rms_after_500": float(np.sqrt(np.mean(X[..., 500:] ** 2)))}


def run_audit():
    protected = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                 for name in ("model.py", "preprocess.py", "preprocess_v2.py", "data_utils.py")}
    records, windows = [], []
    print("STEP 1: every training-file/test cue and window anchor", flush=True)
    for directory, unlabeled in (("Training set", False), ("Single subject test set", True)):
        for path in sorted((ROOT / directory).glob("*.csv")):
            df, cols = load_run(path)
            _, _, provenance = p.extract_cue_windows(df, cols, 2., unlabeled=unlabeled)
            for trial, row in enumerate(provenance, 1):
                record = {"file": path.name, "split": "test" if unlabeled else ("Run3" if "-003_" in path.name else "train"),
                          "trial": trial, **row, "start_minus_cue": row["start"] - row["cue"]}
                windows.append(record)
                print(f"WINDOW {directory}/{path.name} trial={trial}: "
                      f"(cue={row['cue']}, start={row['start']}, delta={record['start_minus_cue']})", flush=True)
    window_frame = pd.DataFrame(windows)
    window_frame.to_csv(OUTPUT / "trial_windows.csv", index=False, encoding="utf-8-sig")
    for split, group in window_frame.groupby("split"):
        counts = group["start_minus_cue"].value_counts().to_dict()
        records.append({"step": 1, "name": split, "n": len(group), "evidence": json.dumps(counts),
                        "passed": bool(group["start_minus_cue"].eq(-500).all())})
    print("STEP 1 SUMMARY:", records, flush=True)

    print("STEP 2: same S001 Run1 trial, V2/V4/V6 statistics", flush=True)
    df, cols = load_run(ROOT / "Training set/S001-001_eeg.csv")
    raw, y, provenance = p.extract_cue_windows(df, cols, 2.)
    versions = {"V2": p.preprocess_variant(raw[:1], "V2"), "V4": p.preprocess_variant(raw[:1], "V4"),
                "V6": p.preprocess_variant(raw[:1], V6)}
    statistics = []
    for name, X in versions.items():
        item = {"step": 2, "name": name, **summary(X, versions["V2"])}
        records.append(item)
        statistics.append(item)
        print(item, flush=True)

    print("STEP 3: forward-filter state and continuous-versus-trial filtering", flush=True)
    car = p.common_average_reference(raw)
    together = p.forward_bandpass(car)
    separately = np.concatenate([p.forward_bandpass(trial[None]) for trial in car])
    sos = butter(6, [8, 30], btype="bandpass", fs=250, output="sos")
    explicit_zero, _ = sosfilt(sos, car, axis=-1, zi=np.zeros((len(sos), len(raw), 8, 2)))
    continuous = p.common_average_reference(df.loc[:, list(EEG_CHANNELS)].to_numpy(np.float32).T[None])
    continuous_filtered = p.forward_bandpass(continuous)
    start, stop = provenance[0]["start"], provenance[0]["stop"]
    continuous_first = continuous_filtered[..., start:stop]
    steady_state = sosfilt_zi(sos)[:, None, None, :] * car[:1, :, :1][None]
    steady_first, _ = sosfilt(sos, car[:1], axis=-1, zi=steady_state)
    without_first_value = p.forward_bandpass(car[:1] - car[:1, :, :1])
    post_detrend = p.quadratic_detrend(p.notch_50hz(car[:1]))
    state = {"step": 3, "name": "filter_state", "batch_equals_separate_trials": bool(np.array_equal(together, separately)),
             "default_equals_explicit_zero_zi": bool(np.array_equal(together, explicit_zero)),
             "continuous_vs_trial_max_abs": float(np.max(np.abs(together[:1] - continuous_first))),
             "continuous_vs_trial_rms": float(np.sqrt(np.mean((together[:1] - continuous_first) ** 2))),
             "CAR_first_values": car[0, :, 0].tolist(), "CAR_channel_means": car[0].mean(-1).tolist(),
             "after_ND_channel_means": post_detrend[0].mean(-1).tolist(),
             "zero_init_peak": float(np.abs(together[0]).max()),
             "steady_init_peak": float(np.abs(steady_first).max()),
             "continuous_peak": float(np.abs(continuous_first).max()),
             "steady_vs_subtract_initial_max_abs": float(np.max(np.abs(steady_first - without_first_value)))}
    print(state, flush=True)
    records.append({**state, "CAR_first_values": json.dumps(state["CAR_first_values"]),
                    "CAR_channel_means": json.dumps(state["CAR_channel_means"]),
                    "after_ND_channel_means": json.dumps(state["after_ND_channel_means"])})
    for name, X in (("V6_zero_init_unscaled", together[:1]), ("whole_CSV_then_window", continuous_first),
                    ("steady_init_diagnostic_only", steady_first), ("N_D_output", post_detrend)):
        item = {"step": 3, "name": name, **summary(X)}
        records.append(item)
        print(item, flush=True)

    print("STEP 4: exact CAR / filtering code paths", flush=True)
    source_lines, first_line = inspect.getsourcelines(p.preprocess_variant)
    for offset, line in enumerate(source_lines):
        print(f"preprocess_v2.py:{first_line + offset}: {line.rstrip()}", flush=True)
    for name, config in (("V2", p.VARIANTS["V2"]), ("V4", p.VARIANTS["V4"]), ("V6", V6)):
        route = "extract_cue_windows(pre_sec=2) -> common_average_reference -> "
        route += "notch_50hz -> quadratic_detrend -> " if config.notch else ""
        route += "forward_bandpass(sosfilt, zero zi) -> " if config.forward else "bandpass_filter(filtfilt) -> "
        route += "float32 -> zscore_per_trial"
        item = {"step": 4, "name": name, "evidence": route, "passed": True}
        records.append(item)
        print(item, flush=True)

    print("STEP 5: first 10 S001 Run1 trials, identical seed42/30epochs, EEGNet2482", flush=True)
    curves = []
    for name, config in (("V2", "V2"), ("V4", "V4"), ("V6", V6)):
        X = p.preprocess_variant(raw[:10], config)
        seed_run(42)
        model = FixedHeadWindowEEGNet().cuda()
        sampler = ReplaySampler(epoch_orders(10, 30, seed=42))
        loader = DataLoader(dataset(X, y[:10]), batch_size=16, sampler=sampler, pin_memory=True)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0.)
        seed_run(42)
        for epoch in range(1, 31):
            sampler.epoch = epoch - 1
            loss = train_one_epoch(model, loader, optimizer, torch.device("cuda:0"))
            metrics = score(model, dataset(X, y[:10]))
            item = {"variant": name, "epoch": epoch, "loss": loss, "train_accuracy": metrics["accuracy"],
                    "pred_0": metrics["predictions"].count(0), "pred_1": metrics["predictions"].count(1)}
            curves.append(item)
            print("OVERFIT", item, flush=True)
        records.append({"step": 5, "name": name, "train_n": 10, "label_counts": str(np.bincount(y[:10], minlength=2).tolist()),
                        "epoch30_accuracy": metrics["accuracy"], "passed": metrics["accuracy"] == 1., "loss": loss})
        del model, optimizer, loader
    pd.DataFrame(curves).to_csv(OUTPUT / "overfit_30epochs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(records).to_csv(OUTPUT / "audit_steps.csv", index=False, encoding="utf-8-sig")
    _save_json(OUTPUT / "audit_evidence.json", {"records": records, "original_source_sha256": protected})
    assert all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest for name, digest in protected.items())
    print("AUDIT COMPLETE: no source pipeline changed.", flush=True)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "console.log").open("w", encoding="utf-8", buffering=1) as handle:
        with contextlib.redirect_stdout(Transcript(sys.stdout, handle)):
            _prepare_runtime()
            run_audit()


if __name__ == "__main__":
    main()
