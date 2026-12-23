"""Composable EEG-only input ablations; original preprocessing stays untouched.

W selects a cue-relative [start,+5s) window at nominal 250 Hz. N is always a
forward iirnotch/lfilter with Q=30, initial state zero per EEG trial/channel.
Only F changes the bandpass: 4th-order filtfilt -> 6th-order forward sosfilt.
All designs use 8-30 Hz; filtering never carries state between EEG trials.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import butter, iirnotch, lfilter, sosfilt, sosfilt_zi

from data_utils import EEG_CHANNELS, LABEL_MAP
from preprocess import bandpass_filter, zscore_per_trial


@dataclass(frozen=True)
class InputVariant:
    pre_sec: float = 0.
    car: bool = False
    notch: bool = False
    detrend: bool = False
    forward: bool = False
    zscore: bool = True
    initial_state: str = "zero"


VARIANTS = {"V0": InputVariant(), "V1": InputVariant(pre_sec=2.),
            "V2": InputVariant(2., car=True), "V3": InputVariant(2., True, True, True),
            "V4": InputVariant(2., True, True, True, True),
            "V5": InputVariant(2., True, True, True, True, False)}


def _eeg(X):
    values = np.asarray(X, dtype=np.float64)
    if values.ndim != 3 or values.shape[1] != 8 or not values.shape[-1] or not np.isfinite(values).all():
        raise ValueError("Expected finite (n_trials,8,n_times) EEG with a nonempty time axis.")
    return values


def common_average_reference(X):
    values = _eeg(X)
    return values - values.mean(axis=1, keepdims=True)


def notch_50hz(X, fs=250, Q=30):
    b, a = iirnotch(50., Q, fs=fs)
    return lfilter(b, a, _eeg(X), axis=-1)


def quadratic_detrend(X):
    values = _eeg(X)
    time = np.linspace(-1., 1., values.shape[-1])
    design = np.column_stack((np.ones_like(time), time, time ** 2))
    rows = values.reshape(-1, len(time))
    coefficients = np.linalg.lstsq(design, rows.T, rcond=None)[0]
    return (rows - (design @ coefficients).T).reshape(values.shape)


def forward_bandpass(X, low=8., high=30., fs=250, order=6, *, initial_state="zero"):
    """Filter independent trials; optionally suppress the DC startup step.

    ``steady`` initializes each trial/channel from its own first sample. It
    uses no other trials, no preceding CSV samples and no future samples.
    ``zero`` retains the historical V4/V6 behavior for reproducible controls.
    """
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    values = _eeg(X)
    if initial_state == "zero":
        return sosfilt(sos, values, axis=-1)
    if initial_state == "steady":
        zi = sosfilt_zi(sos)[:, None, None, :] * values[None, :, :, :1]
        result, _ = sosfilt(sos, values, axis=-1, zi=zi)
        return result
    raise ValueError("initial_state must be 'zero' or 'steady'.")


def preprocess_variant(X, variant):
    """Order: W (caller), C, N, D, bandpass (F or baseline), optional Z."""
    config = VARIANTS[variant] if isinstance(variant, str) else variant
    values = _eeg(X)
    if values.shape[-1] != int((5 + config.pre_sec) * 250):
        raise ValueError("Window length does not match the variant.")
    if config.car:
        values = common_average_reference(values)
    if config.notch:
        values = notch_50hz(values)
    if config.detrend:
        values = quadratic_detrend(values)
    values = (forward_bandpass(values, initial_state=config.initial_state)
              if config.forward else bandpass_filter(values))
    values = values.astype(np.float32)
    result = zscore_per_trial(values) if config.zscore else values.astype(np.float32)
    if result.shape != np.shape(X) or not np.isfinite(result).all():
        raise FloatingPointError("Invalid preprocessed EEG.")
    return result


def extract_cue_windows(df, eeg_cols, pre_sec=0., *, unlabeled=False):
    """Bounded first-marker scan; return windows, y/None and row provenance.

    Includes the cue row and excludes cue+1250. A long window includes 500
    pre-cue samples. Invalid/missing labels and incomplete windows warn/skip.
    """
    if tuple(eeg_cols) != EEG_CHANNELS or not df.index.equals(pd.RangeIndex(len(df))):
        raise ValueError("Expected original row order and the eight ordered EEG columns.")
    if pre_sec not in (0., 2.):
        raise ValueError("Only the two fixed W windows are supported.")
    markers = df["Marker_val"]
    onsets = df.index[markers.isin(["trial_start", "trail_start"])]
    positions = df.columns.get_indexer(eeg_cols)
    trials, labels, provenance = [], [], []
    for onset in onsets:
        cue = markers.iloc[onset + 1:onset + 1001].first_valid_index()
        allowed = ("cue_start",) if unlabeled else tuple(LABEL_MAP)
        if cue is None or markers.iloc[cue] not in allowed:
            print(f"Warning: onset {onset}: no accepted first marker in next 1000 rows; skipped.", flush=True)
            continue
        start, stop = int(cue - pre_sec * 250), int(cue + 1250)
        if start < 0 or stop > len(df):
            print(f"Warning: onset {onset}: window [{start},{stop}) exceeds CSV bounds; skipped.", flush=True)
            continue
        trials.append(df.iloc[start:stop, positions].to_numpy(dtype=np.float32).T)
        if not unlabeled:
            labels.append(LABEL_MAP[markers.iloc[cue]])
        provenance.append({"onset": int(onset), "cue": int(cue), "start": start, "stop": stop})
    X = np.stack(trials) if trials else np.empty((0, 8, int((5 + pre_sec) * 250)), dtype=np.float32)
    y = None if unlabeled else np.asarray(labels, dtype=np.int64)
    return X, y, provenance
