"""Check crop boundaries, per-crop processing, CV leakage, and unchanged weights."""

import unittest

import numpy as np
import torch

from benchmark_training import state_fingerprint
from diagnose_training import cv_folds, seed_run
from evaluate import _prepare_runtime
from model import EEGNet
from overlap_augmentation import (LengthAdaptiveEEGNet, augment_training_trials,
                                  preprocess_full_trials, slice_raw_windows)
from preprocess import bandpass_filter, zscore_per_trial
from run_overlap_augmentation import comparison_row, direction, distribution_table


class OverlapTests(unittest.TestCase):
    def test_exact_crop_starts_labels_and_parent_ids(self):
        raw = np.stack([np.broadcast_to(np.arange(1250, dtype=np.float32) + offset, (8, 1250))
                        for offset in (0, 10000)])
        labels = np.array([0, 1], dtype=np.int64)
        original = raw.copy()
        windows, repeated, parents, starts = slice_raw_windows(raw, labels, [5, 9])
        self.assertEqual(windows.shape, (6, 8, 750))
        np.testing.assert_array_equal(windows[:, 0, 0], [0, 250, 500, 10000, 10250, 10500])
        np.testing.assert_array_equal(repeated, [0, 0, 0, 1, 1, 1])
        np.testing.assert_array_equal(parents, [5, 5, 5, 9, 9, 9])
        np.testing.assert_array_equal(starts, [0, 250, 500, 0, 250, 500])
        np.testing.assert_array_equal(windows[1], raw[0, :, 250:1000])
        np.testing.assert_array_equal(raw, original)

    def test_each_raw_crop_is_filtered_and_normalized_independently(self):
        raw = np.random.default_rng(8).normal(size=(2, 8, 1250)).astype(np.float32)
        labels = np.array([0, 1], dtype=np.int64)
        processed, repeated, _, _ = augment_training_trials(raw, labels)
        for index in range(6):
            trial, crop = divmod(index, 3)
            start = crop * 250
            expected = zscore_per_trial(bandpass_filter(raw[trial:trial+1, :, start:start+750]))[0]
            np.testing.assert_array_equal(processed[index], expected)
        np.testing.assert_allclose(processed.mean(axis=-1), 0, atol=1e-6)
        np.testing.assert_allclose(processed.std(axis=-1), 1, atol=1e-6)
        full = preprocess_full_trials(raw)
        self.assertEqual(full.shape, raw.shape)
        self.assertFalse(np.allclose(processed[1], full[0, :, 250:1000]))
        self.assertEqual(len(repeated), 6)

    def test_cv_splits_original_trials_before_cropping_for_all_sample_counts(self):
        for n in (50, 75, 100):
            raw = np.zeros((n, 8, 1250), dtype=np.float32)
            labels = (np.arange(n) % 2).astype(np.int64)
            heldout_ids = []
            for train, heldout in cv_folds(n):
                windows, repeated, parents, _ = slice_raw_windows(raw[train], labels[train], train)
                self.assertEqual(len(windows), 3 * len(train))
                self.assertEqual(len(repeated), 3 * len(train))
                self.assertFalse(set(parents) & set(heldout))
                self.assertEqual(set(parents), set(train))
                heldout_ids.extend(heldout.tolist())
            self.assertEqual(sorted(heldout_ids), list(range(n)))

    def test_direction_and_strict_point04_threshold(self):
        self.assertEqual(direction(.1, .2), "both_up")
        self.assertEqual(direction(-.1, -.2), "both_down")
        self.assertEqual(direction(.1, -.2), "opposite")
        self.assertEqual(direction(.1, 0), "run3_only")
        self.assertEqual(direction(0, -.1), "cv_only")
        self.assertEqual(direction(1e-16, 0), "unchanged")
        old = {"run3_runs": [{"final_val_ba": .5, "train_n": 100}] * 5,
               "cv_runs": [{"final_val_ba": .5}] * 5}
        for gain, expected in ((.04, False), (.0401, True)):
            entry = {"run3_runs": [{"final_val_ba": .5 + gain, "train_n": 300, "val_n": 10, "seed": seed}
                                   for seed in (42, 43, 44, 45, 46)],
                     "cv_runs": [{"final_val_ba": .6, "fold": fold} for fold in range(1, 6)]}
            row = comparison_row("S001", entry, old)
            self.assertEqual(row["run3_gain_gt_0_04"], expected)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_model_has_identical_parameters_and_identical_1250_forward(self):
        _prepare_runtime()
        seed_run(42)
        original = EEGNet().to("cuda:0").eval()
        seed_run(42)
        adaptive = LengthAdaptiveEEGNet().to("cuda:0").eval()
        self.assertEqual(state_fingerprint(original.state_dict()), state_fingerprint(adaptive.state_dict()))
        self.assertEqual(sum(value.numel() for value in adaptive.parameters()), 2482)
        self.assertEqual({key: tuple(value.shape) for key, value in original.named_parameters()},
                         {key: tuple(value.shape) for key, value in adaptive.named_parameters()})
        X = torch.randn(4, 1, 8, 1250, device="cuda:0")
        with torch.inference_mode():
            self.assertTrue(torch.equal(original(X), adaptive(X)))
            short = adaptive(torch.randn(4, 1, 8, 750, device="cuda:0"))
        self.assertEqual(tuple(short.shape), (4, 2))
        self.assertTrue(torch.isfinite(short).all())
        with self.assertRaises(ValueError):
            adaptive(torch.randn(4, 1, 8, 500, device="cuda:0"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_short_window_backpropagates_to_existing_layers(self):
        _prepare_runtime()
        model = LengthAdaptiveEEGNet().to("cuda:0").train()
        loss = torch.nn.CrossEntropyLoss()(model(torch.randn(4, 1, 8, 750, device="cuda:0")),
                                           torch.tensor([0, 1, 0, 1], device="cuda:0"))
        loss.backward()
        for parameter in model.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(float(model.classifier.weight.grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
