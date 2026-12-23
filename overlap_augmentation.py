"""Raw-trial overlap augmentation and mixed-length execution of existing EEGNet.

The original convolution blocks, classifier and all parameter shapes remain
unchanged. Only 750-point features are adapted from 23 to 39 time positions;
the 1250-point forward path is exactly the original model computation.
"""

import gc
import hashlib
import json

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from benchmark_training import BATCH_SIZE, LEARNING_RATE, ReplaySampler, evaluate_predictions, state_fingerprint
from diagnose_training import epoch_orders, evaluate_training_set, seed_run
from model import EEGNet
from preprocess import bandpass_filter, zscore_per_trial
from test_model import require_finite, train_one_epoch


STARTS = (0, 250, 500)
CROP_POINTS = 750
FULL_POINTS = 1250


def slice_raw_windows(X, y, trial_ids=None):
    """Return trial-major raw crops, repeated labels, parent IDs and starts.

    Call only on raw extracted 5-second trials. CV must select original trials
    first, then pass only its training trials and their IDs to this function.
    """
    X, y = np.asarray(X), np.asarray(y)
    if X.ndim != 3 or X.shape[1:] != (8, FULL_POINTS) or not len(X) or y.shape != (len(X),):
        raise ValueError("Expected nonempty raw (n,8,1250) and matching labels.")
    if X.dtype != np.float32 or y.dtype != np.int64 or not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite float32 raw EEG and binary int64 labels.")
    ids = np.arange(len(X), dtype=np.int64) if trial_ids is None else np.asarray(trial_ids, dtype=np.int64)
    if ids.shape != (len(X),) or len(np.unique(ids)) != len(ids):
        raise ValueError("Original trial IDs must be unique and match trial count.")
    windows = np.stack([X[..., start:start + CROP_POINTS] for start in STARTS], axis=1)
    return (windows.reshape(-1, 8, CROP_POINTS), np.repeat(y, 3),
            np.repeat(ids, 3), np.tile(np.asarray(STARTS, dtype=np.int64), len(X)))


def preprocess_full_trials(X):
    """Keep original full-length validation/test windows, with fixed A filtering."""
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[1:] != (8, FULL_POINTS):
        raise ValueError("Full-window preprocessing expects (n,8,1250).")
    return zscore_per_trial(bandpass_filter(X, low=8.0, high=30.0, fs=250, order=4))


def augment_training_trials(X, y, trial_ids=None):
    """Slice first; filter and z-score each independent 750-point crop in time."""
    windows, labels, parents, starts = slice_raw_windows(X, y, trial_ids)
    processed = zscore_per_trial(bandpass_filter(windows, low=8.0, high=30.0, fs=250, order=4))
    if processed.shape != (3 * len(X), 8, CROP_POINTS) or not np.isfinite(processed).all():
        raise FloatingPointError("Invalid augmented data.")
    return processed, labels, parents, starts


class LengthAdaptiveEEGNet(EEGNet):
    """Original 2482 trainable parameters; no additional trainable layers.

    Use the original 1250-point model and its 624-input classifier. At 750
    input points, adaptive averaging maps the final feature time axis 23->39.
    No resampling of raw EEG, extra validation crops, or untrained second head.
    All 1250-point features pass directly to the unchanged classifier.
    """

    def forward(self, X):
        if X.ndim != 4 or tuple(X.shape[1:3]) != (1, 8) or X.shape[-1] not in (CROP_POINTS, FULL_POINTS):
            raise ValueError("Expected (batch,1,8,750) or (batch,1,8,1250).")
        features = self.block2(self.block1(X))
        target = self.flat_dim // self.F2
        if features.shape[-1] != target:
            features = F.adaptive_avg_pool2d(features, (1, target))
        return self.classifier(features.flatten(start_dim=1))


def make_dataset(X, y, *, validation=False):
    expected_times = (FULL_POINTS,) if validation else (CROP_POINTS, FULL_POINTS)
    if X.ndim != 3 or X.shape[1] != 8 or X.shape[2] not in expected_times or not len(X) or y.shape != (len(X),):
        raise ValueError("Invalid EEG/label shapes for this split.")
    if X.dtype != np.float32 or y.dtype != np.int64 or not np.isfinite(X).all() or set(np.unique(y)) != {0, 1}:
        raise ValueError("Expected finite float32 EEG and both binary int64 labels.")
    print(f"{'Validation' if validation else 'Training'} input={(len(X), 1, 8, X.shape[-1])}, "
          f"labels={np.bincount(y, minlength=2).tolist()}, isfinite=True", flush=True)
    return TensorDataset(torch.from_numpy(X).unsqueeze(1), torch.from_numpy(y))


def train_case(subject, data, seed, tag, output_dir, epochs=100):
    """Use the verified optimizer, batching, max-norm and finite-value checks."""
    seed_run(seed)
    device = torch.device("cuda:0")
    model = LengthAdaptiveEEGNet().to(device)
    initial_hash = state_fingerprint(model.state_dict())
    X_train, y_train, X_val, y_val = data
    training = make_dataset(X_train, y_train)
    validation = make_dataset(X_val, y_val, validation=True)
    orders = epoch_orders(len(y_train), epochs, seed=seed)
    sampler = ReplaySampler(orders)
    train_loader = DataLoader(training, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0, pin_memory=True)
    train_eval = DataLoader(training, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    val_loader = DataLoader(validation, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    seed_run(seed)
    history, best_state = [], None
    best_score, best_epoch = -float("inf"), 0
    for epoch in range(1, epochs + 1):
        sampler.epoch = epoch - 1
        loss = train_one_epoch(model, train_loader, optimizer, device)
        val_ba, counts = evaluate_predictions(model, val_loader, device)
        if not np.isfinite(loss):
            raise FloatingPointError(f"{subject} {tag}: non-finite loss at epoch {epoch}.")
        record = {"epoch": epoch, "train_loss": loss, "val_ba": val_ba,
                  "val_pred_0": counts[0], "val_pred_1": counts[1]}
        if epoch % 20 == 0 or epoch == epochs:
            train_ba, train_counts = evaluate_training_set(model, train_eval, device)
            record.update(train_ba=train_ba, train_pred_0=train_counts[0], train_pred_1=train_counts[1])
            print(f"{subject} {tag} epoch {epoch}/{epochs}: loss={loss:.8f}, train_BA={train_ba:.6f}, "
                  f"val_BA={val_ba:.6f}, val_pred={counts}, all_finite=True", flush=True)
        history.append(record)
        if val_ba > best_score:
            best_score, best_epoch = val_ba, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    require_finite(model.parameters(), "overlap final parameters")
    require_finite(model.buffers(), "overlap final buffers")
    last_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    final = history[-1]
    result = {"subject": subject, "seed": seed, "tag": tag, "epochs": epochs,
              "train_n": len(y_train), "val_n": len(y_val), "train_points": X_train.shape[-1], "val_points": X_val.shape[-1],
              "train_label_counts": np.bincount(y_train, minlength=2).tolist(),
              "val_label_counts": np.bincount(y_val, minlength=2).tolist(),
              "initial_state_sha256": initial_hash,
              "batch_orders_sha256": hashlib.sha256(json.dumps(orders).encode()).hexdigest(),
              "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
              "optimizer_steps_per_epoch": len(train_loader), "optimizer_steps": len(train_loader) * epochs,
              "final_val_ba": final["val_ba"], "final_train_ba": final["train_ba"],
              "val_prediction_counts": [final["val_pred_0"], final["val_pred_1"]],
              "best_val_ba": best_score, "best_epoch": best_epoch, "history": history,
              "all_losses_finite": bool(np.isfinite([row["train_loss"] for row in history]).all())}
    checkpoint = output_dir / "checkpoints" / f"{subject}_{tag}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"best_state": best_state, "last_state": last_state, "subject": subject, "seed": seed,
                "epochs": epochs, "best_epoch": best_epoch, "best_val_ba": best_score,
                "model_config": {key: getattr(model, key) for key in
                  ("time_points", "num_classes", "F1", "D", "F2", "kernel_length", "dropout")},
                "short_feature_adapter": "adaptive_avg_pool2d time 23->39; 1250 path unchanged",
                "train_points": X_train.shape[-1], "val_points": X_val.shape[-1],
                "label_map": {"rest": 0, "move": 1}}, checkpoint)
    result["checkpoint"] = str(checkpoint.relative_to(output_dir))
    del model, optimizer, training, validation, train_loader, train_eval, val_loader, best_state, last_state
    gc.collect()
    torch.cuda.empty_cache()
    return result
