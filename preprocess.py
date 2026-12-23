"""Independent filtering and normalization of EEG trial arrays."""

import numpy as np
from scipy.signal import butter, filtfilt


def bandpass_filter(X, low=8.0, high=30.0, fs=250, order=4):
    """Apply a zero-phase Butterworth bandpass to each trial/channel in time.

    X has shape (n_trials, 8, n_times). Filtering uses float64 arithmetic to
    remove the large DC baseline safely; the returned array is float32.
    Input trials are never concatenated along the time axis or modified.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[1] != 8:
        raise ValueError("Expected X.shape == (n_trials, 8, n_times).")
    b, a = butter(order, [low, high], btype="bandpass", fs=fs)
    filtered = filtfilt(b, a, X, axis=-1)
    return filtered.astype(np.float32)


def zscore_per_trial(X):
    """Normalize each trial/channel independently over time (population std)."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 3 or X.shape[1] != 8:
        raise ValueError("Expected X.shape == (n_trials, 8, n_times).")
    mean = X.mean(axis=-1, keepdims=True)
    std = X.std(axis=-1, keepdims=True)
    return ((X - mean) / (std + 1e-8)).astype(np.float32)
