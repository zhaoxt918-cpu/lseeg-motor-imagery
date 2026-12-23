"""Checks for bounded test extraction, missing runs, and preprocessing order."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from data_utils import EEG_CHANNELS, extract_test_trials, load_subject, load_test
from test_data_utils import make_run
from test_load_all_subjects import check_subject


class ExtractTestTrialsTests(unittest.TestCase):
    def extract(self, df):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            X = extract_test_trials(df, list(EEG_CHANNELS))
        return X, log.getvalue()

    def test_starts_at_cue_ignores_time_and_preserves_input(self):
        df = make_run(1300, {0: "trail_start", 3: "cue_start"})
        original = df.copy(deep=True)
        X, _ = self.extract(df)
        self.assertEqual(X.shape, (1, 8, 1250))
        self.assertEqual(X.dtype, np.float32)
        np.testing.assert_array_equal(X[0], df.loc[3:1252, list(EEG_CHANNELS)].to_numpy().T)
        pd.testing.assert_frame_equal(df, original)

    def test_scan_includes_1000_but_not_1001(self):
        for offset, count in ((1000, 1), (1001, 0)):
            with self.subTest(offset=offset):
                X, log = self.extract(make_run(2300, {0: "trail_start", offset: "cue_start"}))
                self.assertEqual(X.shape, (count, 8, 1250))
                if not count:
                    self.assertIn("onset index 0", log)

    def test_does_not_borrow_cue_from_next_trial(self):
        X, log = self.extract(make_run(1300, {0: "trail_start", 10: "trail_start", 12: "cue_start"}))
        self.assertEqual(X.shape, (1, 8, 1250))
        self.assertIn("onset index 0", log)

    def test_eof_boundary_and_missing_cue(self):
        for length, events, count in (
            (1253, {0: "trail_start", 3: "cue_start"}, 1),
            (1252, {0: "trail_start", 3: "cue_start"}, 0),
            (1300, {0: "trail_start", 3: "cue_stop"}, 0),
            (1300, {}, 0),
        ):
            with self.subTest(length=length, events=events):
                X, _ = self.extract(make_run(length, events))
                self.assertEqual(X.shape, (count, 8, 1250))
                self.assertEqual(X.dtype, np.float32)


class SubjectLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def write_run(self, run, label):
        df = make_run(1300, {0: "trial_start", 3: label})
        df.loc[:, list(EEG_CHANNELS)] += run * 100
        df.to_csv(self.directory / f"S001-{run:03d}_eeg.csv", index=False)
        return df.loc[3:1252, list(EEG_CHANNELS)].to_numpy(dtype=np.float32).T

    def test_each_run_is_preprocessed_before_ordered_concatenation(self):
        raw = [self.write_run(1, "rest"), self.write_run(2, "move"), self.write_run(3, "rest")]
        with patch("data_utils.bandpass_filter", side_effect=lambda X: X + 10) as filtering:
            with patch("data_utils.zscore_per_trial", side_effect=lambda X: X * 2) as normalizing:
                with contextlib.redirect_stdout(io.StringIO()):
                    X_train, y_train, X_val, y_val = load_subject("S001", self.directory)
        self.assertEqual(filtering.call_count, 3)
        self.assertEqual(normalizing.call_count, 3)
        self.assertTrue(all(call.args[0].shape == (1, 8, 1250) for call in filtering.call_args_list))
        np.testing.assert_array_equal(X_train, (np.stack(raw[:2]) + 10) * 2)
        np.testing.assert_array_equal(X_val, (np.stack(raw[2:]) + 10) * 2)
        np.testing.assert_array_equal(y_train, [0, 1])
        np.testing.assert_array_equal(y_val, [0])
        self.assertEqual(y_train.dtype, np.int64)

    def test_missing_run2_keeps_run1_and_validation(self):
        self.write_run(1, "rest")
        self.write_run(3, "move")
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            X_train, y_train, X_val, y_val = load_subject("S001", self.directory)
        self.assertEqual(X_train.shape, (1, 8, 1250))
        self.assertEqual(X_val.shape, (1, 8, 1250))
        self.assertEqual(y_train.tolist(), [0])
        self.assertEqual(y_val.tolist(), [1])
        self.assertIn("Run 2: missing file", log.getvalue())
        self.assertIn("missing Runs: [2]", log.getvalue())

    def test_bad_run_is_warned_and_remaining_runs_are_loaded(self):
        self.write_run(1, "rest")
        self.write_run(3, "move")
        pd.DataFrame({"time": [0, .004]}).to_csv(self.directory / "S001-002_eeg.csv", index=False)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            X_train, _, X_val, _ = load_subject("S001", self.directory)
        self.assertEqual(len(X_train), 1)
        self.assertEqual(len(X_val), 1)
        self.assertIn("failed Runs: [2]", log.getvalue())

    def test_missing_label_warns_without_stopping_other_runs(self):
        self.write_run(1, "rest")
        self.write_run(2, "cue_stop")
        self.write_run(3, "move")
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            X_train, y_train, X_val, _ = load_subject("S001", self.directory)
        self.assertEqual(X_train.shape, (1, 8, 1250))
        self.assertEqual(y_train.tolist(), [0])
        self.assertEqual(len(X_val), 1)
        self.assertIn("not rest/move", log.getvalue())

    def test_missing_all_runs_returns_correct_empty_shapes(self):
        with contextlib.redirect_stdout(io.StringIO()):
            X_train, y_train, X_val, y_val = load_subject("S001", self.directory)
        for X in (X_train, X_val):
            self.assertEqual(X.shape, (0, 8, 1250))
            self.assertEqual(X.dtype, np.float32)
        for y in (y_train, y_val):
            self.assertEqual(y.shape, (0,))
            self.assertEqual(y.dtype, np.int64)

    def test_test_loader_returns_only_eeg_with_filter_then_zscore(self):
        df = make_run(1300, {0: "trail_start", 3: "cue_start"})
        df.to_csv(self.directory / "S001_test.csv", index=False)
        with patch("data_utils.bandpass_filter", side_effect=lambda X: X + 10):
            with patch("data_utils.zscore_per_trial", side_effect=lambda X: X * 2):
                with contextlib.redirect_stdout(io.StringIO()):
                    X_test = load_test("S001", self.directory)
        self.assertIsInstance(X_test, np.ndarray)
        self.assertEqual(X_test.shape, (1, 8, 1250))
        expected = (df.loc[3:1252, list(EEG_CHANNELS)].to_numpy(dtype=np.float32).T + 10) * 2
        np.testing.assert_array_equal(X_test[0], expected)

    def test_missing_test_file_returns_empty_and_warns(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            X = load_test("S001", self.directory)
        self.assertEqual(X.shape, (0, 8, 1250))
        self.assertIn("missing file", log.getvalue())

    def test_runner_reports_one_subject_error_then_checks_the_next(self):
        training = (np.zeros((1, 8, 1250), np.float32), np.array([0], np.int64),
                    np.zeros((1, 8, 1250), np.float32), np.array([1], np.int64))
        with patch("test_load_all_subjects.load_subject", side_effect=[ValueError("fixture failure"), training]):
            with patch("test_load_all_subjects.load_test", return_value=np.zeros((40, 8, 1250), np.float32)):
                with contextlib.redirect_stdout(io.StringIO()):
                    first = check_subject("S001", self.directory, self.directory)
                    second = check_subject("S002", self.directory, self.directory)
        self.assertFalse(first["all_checks"])
        self.assertTrue(second["all_checks"])


if __name__ == "__main__":
    unittest.main()
