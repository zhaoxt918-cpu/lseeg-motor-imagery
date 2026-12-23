"""Focused checks for W/C/N/D/F/Z and unchanged baseline preprocessing."""

import unittest
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

from data_utils import EEG_CHANNELS
from preprocess import bandpass_filter, zscore_per_trial
from preprocess_v2 import (VARIANTS, common_average_reference, extract_cue_windows,
                           forward_bandpass, notch_50hz, preprocess_variant, quadratic_detrend)


class InputPipelineTests(unittest.TestCase):
    def test_v0_bitwise_and_all_variant_shapes(self):
        rng = np.random.default_rng(22)
        short = rng.normal(size=(3, 8, 1250)).astype(np.float32)
        long = rng.normal(size=(3, 8, 1750)).astype(np.float32)
        np.testing.assert_array_equal(preprocess_variant(short, "V0"), zscore_per_trial(bandpass_filter(short)))
        for variant in VARIANTS:
            X = short if variant == "V0" else long
            before = X.copy()
            result = preprocess_variant(X, variant)
            self.assertEqual(result.shape, X.shape)
            self.assertEqual(result.dtype, np.float32)
            self.assertTrue(np.isfinite(result).all())
            np.testing.assert_array_equal(X, before)
            if variant != "V5":
                np.testing.assert_allclose(result.mean(axis=-1), 0, atol=1e-6)
                np.testing.assert_allclose(result.std(axis=-1), 1, atol=1e-6)

    def test_reference_and_quadratic_removal(self):
        t = np.linspace(-1., 1., 1750)
        polynomial = np.broadcast_to(1e5 + 9 * t + 25 * t ** 2, (2, 8, 1750)).copy()
        np.testing.assert_allclose(quadratic_detrend(polynomial), 0, atol=1e-9)
        data = np.random.default_rng(6).normal(size=(2, 8, 1750))
        np.testing.assert_allclose(common_average_reference(data).mean(axis=1), 0, atol=1e-14)

    def test_filter_state_is_reset_and_notch_attenuates_50hz(self):
        data = np.random.default_rng(16).normal(size=(2, 8, 1750))
        batch = forward_bandpass(data)
        single = np.concatenate([forward_bandpass(data[i:i + 1]) for i in range(2)])
        np.testing.assert_array_equal(batch, single)
        sos = butter(6, [8., 30.], btype="bandpass", fs=250, output="sos")
        np.testing.assert_array_equal(batch, sosfilt(sos, data, axis=-1))
        t = np.arange(1750) / 250
        tone = np.broadcast_to(np.sin(2 * np.pi * 50 * t), (1, 8, 1750))
        self.assertLess(np.std(notch_50hz(tone)[..., 500:]) / np.std(tone[..., 500:]), .05)

    def test_window_uses_cue_and_skips_incomplete_tail(self):
        n = 4500
        df = pd.DataFrame({name: np.arange(n, dtype=np.float32) for name in EEG_CHANNELS})
        df["Marker_val"] = pd.Series([None] * n, dtype=object)
        df.loc[0, "Marker_val"] = "trail_start"
        df.loc[750, "Marker_val"] = "move"
        df.loc[4300, "Marker_val"] = "trail_start"
        short, y, _ = extract_cue_windows(df, list(EEG_CHANNELS))
        long, long_y, meta = extract_cue_windows(df, list(EEG_CHANNELS), 2.)
        np.testing.assert_array_equal(long[..., 500:], short)
        np.testing.assert_array_equal(y, long_y)
        self.assertEqual((meta[0]["start"], meta[0]["cue"], meta[0]["stop"]), (250, 750, 2000))
        self.assertEqual(long.shape, (1, 8, 1750))


if __name__ == "__main__":
    unittest.main()
