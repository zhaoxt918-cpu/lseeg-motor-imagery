"""Run the unchanged EEGNet baseline for 20 epochs per subject and time S001."""

import argparse
import contextlib
import csv
import gc
import hashlib
import inspect
import io
import json
import os
from pathlib import Path
import platform
import random
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Sampler

from data_utils import load_subject
from model import EEGNet
from test_load_all_subjects import discover_subjects
from test_model import make_loader, require_finite, run_short_training, train_one_epoch


ROOT = Path(__file__).resolve().parent
EPOCHS = 20
SEED = 42
CURVE_RTOL = 1e-3
CURVE_ATOL = 1e-4
BASE_SIGNATURE = inspect.signature(run_short_training)
BATCH_SIZE = BASE_SIGNATURE.parameters["batch_size"].default
LEARNING_RATE = BASE_SIGNATURE.parameters["learning_rate"].default


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def state_fingerprint(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(name.encode())
        digest.update(tensor.contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def batch_orders(n_samples):
    """Precompute the same shuffled training batches for both devices."""
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    return [torch.randperm(n_samples, generator=generator).tolist() for _ in range(EPOCHS)]


class ReplaySampler(Sampler):
    def __init__(self, orders):
        self.orders = orders
        self.epoch = 0

    def __iter__(self):
        return iter(self.orders[self.epoch])

    def __len__(self):
        return len(self.orders[self.epoch])


class SharedDropoutMasks:
    """Replay identical masks at unchanged p, only for an untimed numerical check.

    Hooks replace the native dropout result with the same inverted-dropout
    operation using a dedicated CPU generator. The model source and p are
    unchanged. Native timing runs never install these hooks.
    """
    def __init__(self, model):
        self.model = model
        self.generator = torch.Generator(device="cpu").manual_seed(SEED)
        self.digest = hashlib.sha256()
        self.calls = 0
        self.handles = []

    def _hook(self, module, inputs, output):
        if not module.training or module.p == 0:
            return output
        X = inputs[0]
        mask = torch.rand(X.shape, generator=self.generator, device="cpu") >= module.p
        self.digest.update(mask.numpy().tobytes())
        self.calls += 1
        return X * mask.to(device=X.device, dtype=X.dtype) / (1 - module.p)

    def __enter__(self):
        for module in self.model.modules():
            if isinstance(module, nn.Dropout):
                self.handles.append(module.register_forward_hook(self._hook))
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()


@torch.inference_mode()
def evaluate_predictions(model, loader, device):
    model.eval()
    truth, predictions = [], []
    for X, y in loader:
        logits = model(X.to(device, non_blocking=True))
        require_finite((logits,), "benchmark validation")
        truth.extend(y.tolist())
        predictions.extend(logits.argmax(1).cpu().tolist())
    score = float(balanced_accuracy_score(truth, predictions))
    if not np.isfinite(score):
        raise FloatingPointError("Non-finite validation BA.")
    return score, np.bincount(predictions, minlength=2).tolist()


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def warm_up(device, data, initial_state):
    """Warm a disposable model; actual training starts from the untouched state."""
    warm_model = EEGNet().to(device)
    warm_model.load_state_dict(initial_state)
    warm_model.train()
    X = torch.from_numpy(data[0][:BATCH_SIZE]).unsqueeze(1).to(device)
    y = torch.from_numpy(data[1][:BATCH_SIZE]).to(device)
    loss = nn.CrossEntropyLoss()(warm_model(X), y)
    loss.backward()
    synchronize(device)
    del loss, X, y, warm_model
    gc.collect()


def run_case(subject, data, device_name, initial_state, output_dir, *, shared_masks=False, timing=False, warmup=False):
    device = torch.device(device_name)
    if warmup:
        warm_up(device, data, initial_state)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    seed_everything()
    model = EEGNet().to(device)
    model.load_state_dict(initial_state)
    initial_hash = state_fingerprint(model.state_dict())
    X_train, y_train, X_val, y_val = data
    ordinary_loader = make_loader(X_train, y_train, BATCH_SIZE, shuffle=False)
    orders = batch_orders(len(y_train))
    sampler = ReplaySampler(orders)
    train_loader = DataLoader(ordinary_loader.dataset, batch_size=BATCH_SIZE, sampler=sampler,
                              num_workers=0, pin_memory=True)
    val_loader = make_loader(X_val, y_val, BATCH_SIZE, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    if device.type == "cuda":
        synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    # Identical clean seeds after initialization/warmup. Native CPU/CUDA dropout
    # still use different RNG implementations; shared-mask diagnostics isolate it.
    seed_everything()
    replay = SharedDropoutMasks(model) if shared_masks else None
    history, best_state = [], None
    best_ba, best_epoch = -float("inf"), 0
    label = f"{subject} {device.type} {'shared-mask diagnostic' if shared_masks else 'native'}"
    wall_start = time.perf_counter()
    with replay if replay is not None else contextlib.nullcontext():
        for epoch in range(EPOCHS):
            sampler.epoch = epoch
            synchronize(device)
            start = time.perf_counter()
            loss = train_one_epoch(model, train_loader, optimizer, device)
            synchronize(device)
            train_seconds = time.perf_counter() - start
            start = time.perf_counter()
            score, prediction_counts = evaluate_predictions(model, val_loader, device)
            synchronize(device)
            val_seconds = time.perf_counter() - start
            if not np.isfinite(loss):
                raise FloatingPointError(f"{label}: non-finite loss at epoch {epoch + 1}.")
            history.append({"epoch": epoch + 1, "train_loss": loss, "val_ba": score,
                            "predicted_0": prediction_counts[0], "predicted_1": prediction_counts[1],
                            "train_seconds": train_seconds, "val_seconds": val_seconds,
                            "epoch_seconds": train_seconds + val_seconds})
            if score > best_ba:
                best_ba, best_epoch = score, epoch + 1
                best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            if timing or epoch in (0, EPOCHS - 1):
                times = (f", train_s={train_seconds:.6f}, val_s={val_seconds:.6f}, "
                         f"epoch_s={train_seconds + val_seconds:.6f}") if timing else ""
                print(f"{label} epoch {epoch + 1}/{EPOCHS}: loss={loss:.8f}, val_BA={score:.6f}, "
                      f"predictions={prediction_counts}{times}", flush=True)
    synchronize(device)
    wall_seconds = time.perf_counter() - wall_start
    result = {
        "subject": subject, "device": device.type, "shared_dropout_masks": shared_masks,
        "epochs": len(history), "train_n": len(y_train), "val_n": len(y_val),
        "train_label_counts": np.bincount(y_train, minlength=2).tolist(),
        "val_label_counts": np.bincount(y_val, minlength=2).tolist(),
        "final_val_ba": history[-1]["val_ba"],
        "final_prediction_counts": [history[-1]["predicted_0"], history[-1]["predicted_1"]],
        "first_train_loss": history[0]["train_loss"], "last_train_loss": history[-1]["train_loss"],
        "train_total_seconds": sum(item["train_seconds"] for item in history),
        "val_total_seconds": sum(item["val_seconds"] for item in history),
        "epoch_total_seconds": sum(item["epoch_seconds"] for item in history),
        "loop_wall_seconds": wall_seconds, "initial_state_sha256": initial_hash,
        "batch_orders_sha256": hashlib.sha256(json.dumps(orders).encode()).hexdigest(),
        "dropout_masks_sha256": replay.digest.hexdigest() if replay is not None else None,
        "dropout_mask_calls": replay.calls if replay is not None else None,
        "all_finite": bool(np.isfinite([item["train_loss"] for item in history]).all()),
        "best_val_ba": best_ba, "best_epoch": best_epoch, "history": history,
    }
    if device.type == "cuda":
        result["peak_allocated_MiB"] = torch.cuda.max_memory_allocated(device) / 2**20
        result["peak_reserved_MiB"] = torch.cuda.max_memory_reserved(device) / 2**20
    checkpoint = output_dir / "checkpoints" / f"{subject}_{device.type}_{'shared' if shared_masks else 'native'}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"best_state": best_state, "best_epoch": best_epoch, "val_balanced_accuracy": best_ba,
                "model_config": {name: getattr(model, name) for name in
                                 ("time_points", "num_classes", "F1", "D", "F2", "kernel_length", "dropout")},
                "subject": subject, "label_map": {"rest": 0, "move": 1}}, checkpoint)
    result["checkpoint"] = str(checkpoint.relative_to(output_dir))
    print(f"FINISHED {label}: BA={result['final_val_ba']:.6f}, pred={result['final_prediction_counts']}, "
          f"loss={result['first_train_loss']:.8f}->{result['last_train_loss']:.8f}, "
          f"epochs={len(history)}, finite={result['all_finite']}, "
          f"peak_allocated_MiB={result.get('peak_allocated_MiB')}", flush=True)
    del model, optimizer, best_state, ordinary_loader, train_loader, val_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def compare_curves(cpu, gpu):
    a = np.array([item["train_loss"] for item in cpu["history"]])
    b = np.array([item["train_loss"] for item in gpu["history"]])
    return {"same_initial_state": cpu["initial_state_sha256"] == gpu["initial_state_sha256"],
            "same_batch_orders": cpu["batch_orders_sha256"] == gpu["batch_orders_sha256"],
            "same_shared_masks": cpu["dropout_masks_sha256"] == gpu["dropout_masks_sha256"]
                                 if cpu["shared_dropout_masks"] else None,
            "bitwise_equal_losses": bool(np.array_equal(a, b)),
            "allclose_losses": bool(np.allclose(a, b, rtol=CURVE_RTOL, atol=CURVE_ATOL)),
            "rtol": CURVE_RTOL, "atol": CURVE_ATOL,
            "max_abs_loss_difference": float(np.abs(a - b).max()),
            "mean_abs_loss_difference": float(np.abs(a - b).mean())}


def load_data(subject, output_dir):
    log = io.StringIO()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(log):
        warnings.simplefilter("always")
        data = load_subject(subject)
    with (output_dir / "loading.log").open("a", encoding="utf-8") as handle:
        handle.write(f"\n--- {subject} ---\n{log.getvalue()}")
        for item in caught:
            handle.write(f"{item.category.__name__}: {item.message}\n")
    for line in log.getvalue().splitlines():
        if line.startswith("Warning:") or "Loaded train Runs:" in line:
            print(line, flush=True)
    for item in caught:
        print(f"Warning: {subject}: {item.category.__name__}: {item.message}", flush=True)
    return data


def write_json(report, output_dir):
    (output_dir / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


def summary_rows(report):
    return [{"subject": result["subject"], "final_val_BA": result["final_val_ba"],
             "pred_0": result["final_prediction_counts"][0], "pred_1": result["final_prediction_counts"][1],
             "first_train_loss": result["first_train_loss"], "last_train_loss": result["last_train_loss"],
             "epochs": result["epochs"], "all_finite": result["all_finite"]} for result in report["subjects"]]


def write_report(report, output_dir):
    rows = summary_rows(report)
    with (output_dir / "subject_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    timing_rows = []
    cpu, gpu = report["cpu_native"], report["gpu_native"]
    for a, b in zip(cpu["history"], gpu["history"]):
        timing_rows.append({"epoch": a["epoch"], "cpu_loss": a["train_loss"], "gpu_loss": b["train_loss"],
                            "cpu_train_s": a["train_seconds"], "gpu_train_s": b["train_seconds"],
                            "cpu_val_s": a["val_seconds"], "gpu_val_s": b["val_seconds"],
                            "cpu_epoch_s": a["epoch_seconds"], "gpu_epoch_s": b["epoch_seconds"]})
    with (output_dir / "s001_timing.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(timing_rows[0]))
        writer.writeheader()
        writer.writerows(timing_rows)
    lines = ["# 20-epoch baseline observations", "", "## Configuration", "", "```json",
             json.dumps(report["configuration"], indent=2, ensure_ascii=False), "```", "",
             "## Final epoch per subject", "",
             "|Subject|Final val BA|Predicted 0|Predicted 1|First train loss|Last train loss|",
             "|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"|{row['subject']}|{row['final_val_BA']:.6f}|{row['pred_0']}|{row['pred_1']}|{row['first_train_loss']:.8f}|{row['last_train_loss']:.8f}|")
    lines += ["", "```json", json.dumps(report["distribution"], indent=2), "```", "",
              "![Final validation BA](val_ba.png)", "", "## S001 native CPU/GPU timing", "",
              "Epoch times include training and validation, with CUDA synchronization. CSV loading, preprocessing, "
              "model/optimizer initialization, one disposable warmup step, and checkpoint saving are excluded. "
              "Loop wall time additionally includes progress output and best-state CPU copies. CPU uses four or fewer threads, matching test_model.py.", "",
              "|Epoch|CPU train s|CPU val s|CPU epoch s|GPU train s|GPU val s|GPU epoch s|",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in timing_rows:
        lines.append(f"|{row['epoch']}|{row['cpu_train_s']:.6f}|{row['cpu_val_s']:.6f}|{row['cpu_epoch_s']:.6f}|{row['gpu_train_s']:.6f}|{row['gpu_val_s']:.6f}|{row['gpu_epoch_s']:.6f}|")
    lines += ["", "```json", json.dumps(report["timing_totals"], indent=2), "```", "",
              "## CPU/GPU loss comparison", "",
              "Native timing keeps the original device-specific dropout. A separate diagnostic replays identical "
              "dropout masks at the original probability (0.5), without using its timings for the speed comparison. "
              "Both comparisons use identical initial weights and batch orders. Tolerances were fixed before execution.", "",
              "```json", json.dumps(report["loss_comparisons"], indent=2), "```", "",
              "![Loss comparison](s001_loss_comparison.png)", "", "## Memory and integrity", "", "```json",
              json.dumps({"memory": report["memory"], "protected_files_unchanged": report["protected_files_unchanged"],
                          "errors": report["errors"]}, indent=2), "```", "",
              "Memory means PyTorch CUDA allocated/reserved peaks, not total process or system VRAM usage.", "",
              "[Full epoch records](results.json) · [Subject table](subject_summary.csv) · "
              "[Timing table](s001_timing.csv) · [Data loading output](loading.log)", "",
              "[PyTorch reproducibility](https://docs.pytorch.org/docs/2.11/notes/randomness.html) · "
              "[PyTorch numerical accuracy](https://docs.pytorch.org/docs/2.11/notes/numerical_accuracy.html)"]
    (output_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_results(report, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = summary_rows(report)
    fig, ax = plt.subplots(figsize=(12, 4), layout="constrained")
    bars = ax.bar([row["subject"] for row in rows], [row["final_val_BA"] for row in rows], color="#008577")
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    ax.set(title="Final validation balanced accuracy after 20 epochs", ylabel="Balanced accuracy", ylim=(0, 1.08))
    ax.tick_params(axis="x", rotation=45)
    fig.savefig(output_dir / "val_ba.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for column, (cpu, gpu, title) in enumerate([
        (report["cpu_native"], report["gpu_native"], "Native dropout / timed"),
        (report["cpu_shared"], report["gpu_shared"], "Shared dropout masks / diagnostic"),
    ]):
        x = np.arange(1, EPOCHS + 1)
        a = np.array([item["train_loss"] for item in cpu["history"]])
        b = np.array([item["train_loss"] for item in gpu["history"]])
        axes[0, column].plot(x, a, label="CPU", color="#008577", marker=".")
        axes[0, column].plot(x, b, label="GPU", color="#EA7C39", marker=".", linestyle="--")
        axes[0, column].set(title=title, ylabel="Train loss")
        axes[0, column].legend()
        axes[1, column].plot(x, np.abs(a - b), color="#475569", marker=".")
        axes[1, column].set(xlabel="Epoch", ylabel="Absolute CPU/GPU loss difference")
        axes[1, column].ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
        for ax in axes[:, column]:
            ax.grid(alpha=.2)
    fig.savefig(output_dir / "s001_loss_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "short_training_20epochs")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experiment.")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "loading.log").write_text("", encoding="utf-8")
    protected = [ROOT / name for name in ("data_utils.py", "preprocess.py", "model.py")]
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}
    torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_everything()
    base_model = EEGNet()
    initial_state = {name: tensor.detach().cpu().clone() for name, tensor in base_model.state_dict().items()}
    optimizer = torch.optim.Adam(base_model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    configuration = {"epochs": EPOCHS, "optimizer": "Adam", "optimizer_defaults": optimizer.defaults,
                     "lr": LEARNING_RATE, "weight_decay": optimizer.defaults["weight_decay"],
                     "batch_size": BATCH_SIZE, "loss": str(criterion), "class_weights": None,
                     "scheduler": None, "label_smoothing": criterion.label_smoothing,
                     "model": {name: getattr(base_model, name) for name in
                               ("chans", "time_points", "num_classes", "F1", "D", "F2", "kernel_length", "dropout")},
                     "seed": SEED, "shuffle": "fixed-seed training permutations; validation order unchanged",
                     "cpu_intra_op_threads": torch.get_num_threads(), "cpu_inter_op_threads": torch.get_num_interop_threads(),
                     "cpu": platform.processor(), "logical_cpu_count": os.cpu_count(),
                     "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
                     "cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
                     "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                     "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "AMP": False,
                     "curve_tolerance_rtol": CURVE_RTOL, "curve_tolerance_atol": CURVE_ATOL}
    report = {"configuration": configuration, "subjects": [], "errors": []}
    print("CURRENT CONFIGURATION\n" + json.dumps(configuration, indent=2), flush=True)
    subjects = discover_subjects(ROOT / "Training set")
    print(f"SUBJECTS ({len(subjects)}): {subjects}", flush=True)
    data_s001 = None
    for index, subject in enumerate(subjects, 1):
        print(f"\nSUBJECT {index}/{len(subjects)}: {subject}", flush=True)
        try:
            data = load_data(subject, output_dir)
            if subject == "S001":
                data_s001 = data
            result = run_case(subject, data, "cuda:0", initial_state, output_dir,
                              timing=subject == "S001", warmup=subject == "S001")
            report["subjects"].append(result)
        except Exception as error:
            print(f"Warning: {subject}: {type(error).__name__}: {error}; continuing.", flush=True)
            report["errors"].append({"subject": subject, "error": f"{type(error).__name__}: {error}"})
        write_json(report, output_dir)
    print("\nALL SUBJECT FINAL-EPOCH RESULTS", flush=True)
    print(pd.DataFrame(summary_rows(report)).to_string(index=False), flush=True)
    scores = [result["final_val_ba"] for result in report["subjects"]]
    report["distribution"] = {"completed": len(scores), "expected": len(subjects), "min": min(scores),
                              "median": float(np.median(scores)), "max": max(scores),
                              "single_class_predictions": sum(0 in result["final_prediction_counts"] for result in report["subjects"])}
    print("BA DISTRIBUTION:", report["distribution"], flush=True)
    report["gpu_native"] = next(result for result in report["subjects"] if result["subject"] == "S001")
    print("\nS001 CPU NATIVE TIMING (same weights and batches as GPU above)", flush=True)
    report["cpu_native"] = run_case("S001", data_s001, "cpu", initial_state, output_dir, timing=True, warmup=True)
    print("\nS001 SHARED-DROPOUT NUMERICAL CHECK (not used for speed comparison)", flush=True)
    report["cpu_shared"] = run_case("S001", data_s001, "cpu", initial_state, output_dir, shared_masks=True)
    report["gpu_shared"] = run_case("S001", data_s001, "cuda:0", initial_state, output_dir, shared_masks=True)
    report["loss_comparisons"] = {"native": compare_curves(report["cpu_native"], report["gpu_native"]),
                                  "shared_masks": compare_curves(report["cpu_shared"], report["gpu_shared"])}
    report["timing_totals"] = {kind: {key: report[kind][key] for key in
                                     ("train_total_seconds", "val_total_seconds", "epoch_total_seconds", "loop_wall_seconds")}
                                for kind in ("cpu_native", "gpu_native")}
    report["timing_totals"]["cpu_over_gpu_epoch_time_ratio"] = report["cpu_native"]["epoch_total_seconds"] / report["gpu_native"]["epoch_total_seconds"]
    cuda_results = report["subjects"] + [report["gpu_shared"]]
    report["memory"] = {"peak_allocated_MiB": max(result["peak_allocated_MiB"] for result in cuda_results),
                        "peak_reserved_MiB": max(result["peak_reserved_MiB"] for result in cuda_results),
                        "native_S001_allocated_MiB": report["gpu_native"]["peak_allocated_MiB"],
                        "native_S001_reserved_MiB": report["gpu_native"]["peak_reserved_MiB"]}
    report["protected_files_unchanged"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name] for path in protected}
    print("LOSS COMPARISONS:", json.dumps(report["loss_comparisons"], indent=2), flush=True)
    print("TIMING TOTALS:", json.dumps(report["timing_totals"], indent=2), flush=True)
    print("GPU MEMORY:", report["memory"], flush=True)
    print("PROTECTED FILES:", report["protected_files_unchanged"], flush=True)
    write_json(report, output_dir)
    plot_results(report, output_dir)
    write_report(report, output_dir)
    print(f"REPORT: {output_dir / 'report.md'}", flush=True)
    return 0 if not report["errors"] and len(scores) == len(subjects) and all(report["protected_files_unchanged"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
