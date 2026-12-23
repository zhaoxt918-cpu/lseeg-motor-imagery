"""Regression tests for the independently initialized causal bandpass."""

import unittest

import numpy as np
from scipy.signal import butter, sosfilt

from preprocess_v2 import forward_bandpass


class ForwardStateTests(unittest.TestCase):
    def test_legacy_zero_state_unchanged(self):
        X = np.random.default_rng(42).normal(size=(3, 8, 1750))
        expected = sosfilt(butter(6, [8, 30], btype="bandpass", fs=250, output="sos"), X, axis=-1)
        np.testing.assert_array_equal(forward_bandpass(X), expected)

    def test_independent_dc_offsets_do_not_generate_startup_ringing(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(3, 8, 1750))
        offsets = rng.uniform(-50000, 50000, size=(3, 8, 1))
        np.testing.assert_allclose(forward_bandpass(X + offsets, initial_state="steady"),
                                   forward_bandpass(X, initial_state="steady"), atol=1e-8, rtol=1e-8)
        constant = np.broadcast_to(offsets, X.shape)
        self.assertLess(np.abs(forward_bandpass(constant, initial_state="steady")).max(), 1e-8)

    def test_trial_isolation_and_causality(self):
        X = np.random.default_rng(42).normal(size=(3, 8, 1750))
        batch = forward_bandpass(X, initial_state="steady")
        separate = np.concatenate([forward_bandpass(row[None], initial_state="steady") for row in X])
        np.testing.assert_array_equal(batch, separate)
        changed = X.copy()
        changed[..., 800:] += 1000
        np.testing.assert_array_equal(batch[..., :800], forward_bandpass(changed, initial_state="steady")[..., :800])


if __name__ == "__main__":
    unittest.main()
