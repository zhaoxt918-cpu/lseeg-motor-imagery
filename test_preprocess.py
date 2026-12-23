"""Check preprocessing and apply it to the fixed S001 train/validation split."""

import argparse
from pathlib import Path
import unittest

import numpy as np

from data_utils import extract_trials, load_run
from preprocess import bandpass_filter, zscore_per_trial


def load_s001_splits(data_dir):
    """Load Run1+Run2 for training and Run3 for validation, preserving order."""
    runs = []
    for run in (1, 2, 3):
        csv_path = Path(data_dir) / f"S001-{run:03d}_eeg.csv"
        print(f"\nLoading {csv_path.name}")
        df, eeg_cols = load_run(csv_path)
        X, y, _ = extract_trials(df, eeg_cols, sfreq=250, win_sec=5.0)
        runs.append((X, y))
    X_train = np.concatenate([runs[0][0], runs[1][0]], axis=0)
    y_train = np.concatenate([runs[0][1], runs[1][1]], axis=0)
    X_val, y_val = runs[2]
    return X_train, y_train, X_val, y_val


def print_stats(stage, X, y):
    """Report shape, labels, amplitude statistics, and finiteness for a stage."""
    print(f"\n{stage}: shape={X.shape}, dtype={X.dtype}")
    print(f"Labels [rest, move]: {np.bincount(y, minlength=2).tolist()}")
    print(
        f"min={X.min():.6f}, max={X.max():.6f}, "
        f"mean={X.mean(dtype=np.float64):.6f}, std={X.std(dtype=np.float64):.6f}"
    )
    print(f"np.isfinite(X).all(): {bool(np.isfinite(X).all())}")


def preprocess_split(name, X, y):
    """Filter already extracted trials, then normalize without shared statistics."""
    print_stats(f"{name} / raw", X, y)
    filtered = bandpass_filter(X)
    print_stats(f"{name} / bandpass 8-30 Hz", filtered, y)
    print(f"Shape unchanged after filtering: {filtered.shape == X.shape}")
    assert filtered.shape == X.shape
    assert filtered.dtype == np.float32
    assert np.isfinite(filtered).all()

    normalized = zscore_per_trial(filtered)
    print_stats(f"{name} / bandpass + per-trial z-score", normalized, y)
    print(f"Shape unchanged after z-score: {normalized.shape == X.shape}")
    assert normalized.shape == X.shape
    assert normalized.dtype == np.float32
    assert np.isfinite(normalized).all()

    means = normalized.mean(axis=-1, dtype=np.float64)
    stds = normalized.std(axis=-1, dtype=np.float64)
    nonconstant = filtered.std(axis=-1, dtype=np.float64) > 1e-6
    print(f"Per-trial/channel max |mean|: {np.abs(means).max():.3e}")
    print(f"Per-trial/channel std range: [{stds.min():.6f}, {stds.max():.6f}]")
    np.testing.assert_allclose(means, 0, atol=1e-6)
    np.testing.assert_allclose(stds[nonconstant], 1, atol=1e-5)
    return normalized


class PreprocessTests(unittest.TestCase):
    def test_bandpass_removes_dc_and_rejects_out_of_band_signals(self):
        time = np.arange(1250) / 250
        signal = 250000 + sum(np.sin(2 * np.pi * freq * time) for freq in (2, 15, 60))
        X = np.broadcast_to(signal, (2, 8, 1250)).astype(np.float32)
        filtered = bandpass_filter(X)[0, 0, 125:-125]
        interior_time = time[125:-125]
        amplitudes = {
            freq: 2 * abs(np.mean(filtered * np.exp(-2j * np.pi * freq * interior_time)))
            for freq in (2, 15, 60)
        }
        self.assertLess(abs(filtered.mean()), 0.02)
        self.assertLess(amplitudes[2], 0.02)
        self.assertGreater(amplitudes[15], 0.9)
        self.assertLess(amplitudes[15], 1.1)
        self.assertLess(amplitudes[60], 0.05)

    def test_filter_has_no_interior_phase_shift(self):
        time = np.arange(1250) / 250
        signal = np.sin(2 * np.pi * 15 * time)
        X = np.broadcast_to(signal, (1, 8, 1250)).astype(np.float32)
        filtered = bandpass_filter(X)[0, 0, 125:-125]
        quadrature = np.cos(2 * np.pi * 15 * time[125:-125])
        self.assertLess(abs(2 * np.mean(filtered * quadrature)), 0.001)

    def test_filter_does_not_mix_trials_or_channels(self):
        X = np.zeros((2, 8, 1250), dtype=np.float32)
        X[1, 3, 625] = 10
        filtered = bandpass_filter(X)
        np.testing.assert_array_equal(filtered[0], 0)
        np.testing.assert_array_equal(np.delete(filtered[1], 3, axis=0), 0)
        self.assertGreater(np.abs(filtered[1, 3]).max(), 0)

    def test_zscore_uses_each_trial_channel_independently(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(3, 8, 1250)) * np.arange(1, 9)[None, :, None]
        X += np.arange(24).reshape(3, 8, 1) * 1000
        normalized = zscore_per_trial(X.astype(np.float32))
        np.testing.assert_allclose(normalized.mean(axis=-1), 0, atol=1e-6)
        np.testing.assert_allclose(normalized.std(axis=-1), 1, atol=1e-6)

    def test_zscore_constant_channels_are_finite_zeros(self):
        normalized = zscore_per_trial(np.full((2, 8, 1250), 3.5, dtype=np.float32))
        self.assertTrue(np.isfinite(normalized).all())
        np.testing.assert_array_equal(normalized, 0)

    def test_shape_dtype_and_input_are_preserved(self):
        X = np.random.default_rng(7).normal(size=(2, 8, 1250)).astype(np.float32)
        original = X.copy()
        for operation in (bandpass_filter, zscore_per_trial):
            with self.subTest(operation=operation.__name__):
                processed = operation(X)
                self.assertEqual(processed.shape, X.shape)
                self.assertEqual(processed.dtype, np.float32)
                self.assertTrue(np.isfinite(processed).all())
                np.testing.assert_array_equal(X, original)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path,
        default=Path(__file__).resolve().parent / "Training set",
    )
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PreprocessTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    X_train, y_train, X_val, y_val = load_s001_splits(args.data_dir)
    X_train = preprocess_split("train (Run1+Run2)", X_train, y_train)
    X_val = preprocess_split("val (Run3)", X_val, y_val)
    print(f"\nFinal X_train.shape: {X_train.shape}; X_val.shape: {X_val.shape}")
    print("S001 preprocessing checks: PASS")


if __name__ == "__main__":
    main()
