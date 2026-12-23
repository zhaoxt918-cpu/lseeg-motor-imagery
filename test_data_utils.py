"""Focused checks for cue alignment, bounded scans, and window boundaries."""

import contextlib
import io
import unittest

import numpy as np
import pandas as pd

from data_utils import EEG_CHANNELS, extract_trials


def make_run(n_rows, events):
    df = pd.DataFrame(
        {name: np.arange(n_rows) + channel * 10000 for channel, name in enumerate(EEG_CHANNELS)}
    )
    df.insert(0, "time", np.arange(n_rows) / 250)
    df["Marker_val"] = pd.Series([events.get(i) for i in range(n_rows)], dtype=object)
    return df


class ExtractTrialsTests(unittest.TestCase):
    def extract(self, df, **kwargs):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = extract_trials(df, list(EEG_CHANNELS), **kwargs)
        return result, output.getvalue()

    def test_window_starts_at_label_and_preserves_input(self):
        df = make_run(1255, {0: "trial_start", 3: "rest"})
        original = df.copy(deep=True)
        (X, y, offsets), _ = self.extract(df)
        self.assertEqual(X.shape, (1, 8, 1250))
        np.testing.assert_array_equal(X[0], df.loc[3:1252, list(EEG_CHANNELS)].to_numpy().T)
        np.testing.assert_array_equal(y, [0])
        self.assertEqual(X.dtype, np.float32)
        self.assertEqual(y.dtype, np.int64)
        self.assertEqual(offsets, [3])
        pd.testing.assert_frame_equal(df, original)

    def test_scan_includes_1000_but_excludes_1001(self):
        for offset, expected_count in ((1000, 1), (1001, 0)):
            with self.subTest(offset=offset):
                df = make_run(2300, {0: "trial_start", offset: "move"})
                (X, y, offsets), output = self.extract(df)
                self.assertEqual(X.shape, (expected_count, 8, 1250))
                self.assertEqual(y.tolist(), [1] if expected_count else [])
                self.assertEqual(offsets, [offset] if expected_count else [])
                if not expected_count:
                    self.assertIn("onset index 0", output)

    def test_first_nonnull_marker_must_be_a_label(self):
        df = make_run(1300, {0: "trial_start", 2: "cue_stop", 3: "rest"})
        (X, y, offsets), output = self.extract(df)
        self.assertEqual(X.shape, (0, 8, 1250))
        self.assertEqual(y.dtype, np.int64)
        self.assertEqual(offsets, [])
        self.assertIn("cue_stop", output)
        self.assertIn("onset index 0", output)

    def test_does_not_take_label_after_another_onset(self):
        df = make_run(1300, {0: "trial_start", 10: "trail_start", 12: "move"})
        (X, y, offsets), output = self.extract(df)
        self.assertEqual(X.shape, (1, 8, 1250))
        self.assertEqual(y.tolist(), [1])
        self.assertEqual(offsets, [2])
        self.assertIn("onset index 0", output)

    def test_window_at_eof_is_valid_but_truncated_window_is_skipped(self):
        for n_rows, expected_count in ((1252, 1), (1251, 0)):
            with self.subTest(n_rows=n_rows):
                df = make_run(n_rows, {0: "trial_start", 2: "rest"})
                (X, _, offsets), output = self.extract(df)
                self.assertEqual(X.shape, (expected_count, 8, 1250))
                self.assertEqual(offsets, [2] if expected_count else [])
                if not expected_count:
                    self.assertIn("exceeds", output)

    def test_no_onsets_returns_correct_empty_arrays(self):
        (X, y, offsets), _ = self.extract(make_run(20, {}))
        self.assertEqual(X.shape, (0, 8, 1250))
        self.assertEqual(X.dtype, np.float32)
        self.assertEqual(y.shape, (0,))
        self.assertEqual(y.dtype, np.int64)
        self.assertEqual(offsets, [])


if __name__ == "__main__":
    unittest.main()
