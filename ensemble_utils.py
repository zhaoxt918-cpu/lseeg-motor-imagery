"""Frozen-model probabilities, strictly causal centering and submission checks."""

import numpy as np
import pandas as pd
import torch

from benchmark_training import state_fingerprint


def causal_center(probabilities, warmup=5):
    """Subtract original previous probability mean; exclude current/future trials.

    Scores after warmup can be negative; they are centered scores, not new
    probabilities. Reset this function independently for each subject/session.
    """
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values):
        raise ValueError("Expected nonempty (n_trials,2) softmax probabilities.")
    if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1):
        raise ValueError("Probabilities must be finite and in [0,1].")
    if not np.allclose(values.sum(1), 1., atol=1e-6, rtol=0):
        raise ValueError("Each probability row must sum to one.")
    if not isinstance(warmup, int) or warmup < 1:
        raise ValueError("warmup must be a positive integer.")
    scores, move_threshold = values.copy(), np.full(len(values), .5)
    previous_sum = np.zeros(2, dtype=np.float64)
    for i, current in enumerate(values):
        if i >= warmup:
            previous_mean = previous_sum / i
            scores[i] = current - previous_mean
            move_threshold[i] = previous_mean[1]
        previous_sum += current
    return scores.argmax(1).astype(np.int64), scores, move_threshold


@torch.inference_mode()
def predict_probabilities(model, X):
    if X.shape[1:] != (8,1750) or X.dtype != np.float32 or not np.isfinite(X).all():
        raise ValueError("Expected finite V6 float32 EEG (n,8,1750).")
    model.eval()
    before = state_fingerprint(model.state_dict())
    chunks = []
    for start in range(0,len(X),16):
        logits = model(torch.from_numpy(X[start:start+16]).unsqueeze(1).cuda())
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError("Nonfinite inference logits.")
        chunks.append(logits.softmax(1).cpu().numpy().astype(np.float64))
    result = np.concatenate(chunks)
    assert np.isfinite(result).all() and np.allclose(result.sum(1),1.,atol=1e-6,rtol=0)
    assert before == state_fingerprint(model.state_dict())
    return result


def submission_frame(predictions):
    """Numeric subject order, then original trial order; no quota correction."""
    if len(predictions) != 17:
        raise ValueError("Submission requires exactly the 17 available test subjects.")
    labels = []
    for subject in sorted(predictions, key=lambda value:int(value[1:])):
        values = np.asarray(predictions[subject])
        if values.shape != (40,) or not np.isin(values,[0,1]).all():
            raise ValueError(f"{subject}: need exactly40 binary predictions.")
        labels.extend(np.where(values == 0,"rest","move").tolist())
    frame = pd.DataFrame({"ID":np.arange(680,dtype=np.int64),"TARGET":labels})
    validate_submission(frame)
    return frame


def validate_submission(frame):
    if list(frame.columns) != ["ID","TARGET"] or len(frame) != 680:
        raise ValueError("Expected exactly680 rows and columns ID,TARGET.")
    if not np.array_equal(frame["ID"].to_numpy(),np.arange(680)) or frame["ID"].duplicated().any():
        raise ValueError("IDs must be unique ascending integers 0..679.")
    if frame.isna().any().any() or not frame.TARGET.isin(["rest","move"]).all():
        raise ValueError("TARGET must contain only rest/move without missing values.")
