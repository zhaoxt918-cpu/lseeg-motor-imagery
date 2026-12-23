"""Checks for one-pass band routing, unchanged splits, and paired comparisons."""

import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import run_filter_band_experiment as experiment
from preprocess import bandpass_filter, zscore_per_trial


class FilterExperimentTests(unittest.TestCase):
    def test_wide_band_filters_raw_trials_once_and_preserves_missing_run2_split(self):
        time = np.arange(1250) / 250
        signal = np.sin(2 * np.pi * 10 * time) + np.sin(2 * np.pi * 35 * time)
        raw_train = np.broadcast_to(signal, (2, 8, 1250)).astype(np.float32).copy()
        raw_val = np.broadcast_to(np.sin(2 * np.pi * 6 * time) + .4 * signal, (2, 8, 1250)).astype(np.float32).copy()
        labels_train, labels_val = np.array([0, 1], dtype=np.int64), np.array([1, 0], dtype=np.int64)
        fingerprint = experiment.array_hash(raw_train)
        with tempfile.TemporaryDirectory(dir=experiment.ROOT, prefix="band_test_") as folder:
            directory = Path(folder).resolve()
            self.assertTrue(directory.is_relative_to(experiment.ROOT))
            for run in (1, 3):
                (directory / f"S007-{run:03d}_eeg.csv").write_text("mock source", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()), \
                 patch.object(experiment, "load_run", return_value=(None, ["Fz", "C3", "Cz", "C4", "PO7", "Pz", "PO8", "Oz"])), \
                 patch.object(experiment, "extract_trials", side_effect=[(raw_train, labels_train, [750, 750]), (raw_val, labels_val, [750, 750])]):
                data, provenance = experiment.load_subject_for_band("S007", 4, 40, directory)
        np.testing.assert_array_equal(data[0], zscore_per_trial(bandpass_filter(raw_train, low=4, high=40)))
        np.testing.assert_array_equal(data[1], labels_train)
        np.testing.assert_array_equal(data[2], zscore_per_trial(bandpass_filter(raw_val, low=4, high=40)))
        np.testing.assert_array_equal(data[3], labels_val)
        self.assertEqual([run["run"] for run in provenance], [1, 3])
        self.assertEqual(fingerprint, experiment.array_hash(raw_train))
        wrong_double_filter = zscore_per_trial(bandpass_filter(bandpass_filter(raw_train), low=4, high=40))
        self.assertFalse(np.allclose(data[0], wrong_double_filter))

    def test_filter_bands_have_distinct_expected_spectral_outputs(self):
        time = np.arange(1250) / 250
        signal = sum(np.sin(2 * np.pi * frequency * time) for frequency in (6, 10, 25, 35))
        raw = np.broadcast_to(signal, (1, 8, 1250)).astype(np.float32).copy()
        amplitudes = {}
        for group, (low, high) in experiment.BANDS.items():
            output = bandpass_filter(raw, low=low, high=high)
            self.assertEqual(output.shape, raw.shape)
            self.assertTrue(np.isfinite(output).all())
            central = output[0, 0, 250:1000]
            amplitudes[group] = {frequency: abs(2 / len(central) * np.sum(central * np.exp(-2j * np.pi * frequency * time[250:1000])))
                                 for frequency in (6, 10, 25, 35)}
        self.assertGreater(amplitudes["B"][35], .8)
        self.assertLess(amplitudes["A"][35], .2)
        self.assertGreater(amplitudes["A"][25], .8)
        self.assertLess(amplitudes["C"][25], .1)
        self.assertGreater(amplitudes["C"][10], .8)

    def test_summary_distributions_signed_differences_and_ties(self):
        values = {"A": ((.6, .7), (.8, .6)), "B": ((.7, .6), (.8, .8)), "C": ((.5, .8), (.7, .7))}
        rows = [{"group": group, "subject": subject, "mean_run3_ba": pair[0], "std_run3_ba": .02, "cv_mean_ba": pair[1]}
                for group, entries in values.items() for subject, pair in zip(("S001", "S002"), entries)]
        summary, subjects = experiment.comparison_tables(rows)
        summary, subjects = summary.set_index("group"), subjects.set_index("subject")
        self.assertAlmostEqual(summary.loc["B", "run3_median"], .75)
        self.assertAlmostEqual(summary.loc["B", "delta_run3_median_vs_A"], .05)
        self.assertAlmostEqual(subjects.loc["S001", "C_run3_delta_vs_A"], -.1)
        self.assertEqual(subjects.loc["S002", "best_run3_group"], "A/B")
        self.assertAlmostEqual(subjects.loc["S002", "best_run3_delta_vs_A"], 0)
        self.assertEqual(subjects.loc["S001", "best_cv_group"], "C")

    def test_control_checks_reject_changed_seed_batches_and_fold_membership(self):
        reference = {"seed": 42, "epochs": 100, "train_n": 80, "val_n": 20,
                     "train_label_counts": [40, 40], "val_label_counts": [10, 10],
                     "initial_state_sha256": "weights", "batch_orders_sha256": "orders",
                     "fold": 1, "train_indices": [0, 1], "val_indices": [2, 3],
                     "history": [{"train_loss": .4}], "final_val_ba": .7, "val_prediction_counts": [10, 10]}
        self.assertTrue(all(experiment.compare_run(reference, reference, require_loss_match=True).values()))
        for key, value in (("seed", 43), ("initial_state_sha256", "changed"),
                           ("batch_orders_sha256", "changed"), ("val_indices", [1, 3])):
            changed = copy.deepcopy(reference)
            changed[key] = value
            self.assertFalse(all(experiment.compare_run(changed, reference).values()))


if __name__ == "__main__":
    unittest.main()
