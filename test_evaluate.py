"""Verify evaluator contracts, CV isolation, and one real finite CUDA run."""

import contextlib
import importlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import evaluate
from diagnose_training import cv_folds


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=evaluate.ROOT, prefix="evaluate_test_")
        self.output = Path(self.directory.name).resolve()
        self.assertTrue(self.output.is_relative_to(evaluate.ROOT))
        self.addCleanup(self.directory.cleanup)
        self.silence = contextlib.redirect_stdout(io.StringIO())
        self.silence.__enter__()
        self.addCleanup(self.silence.__exit__, None, None, None)

    def test_import_does_not_train_initialize_cuda_or_create_artifacts(self):
        with patch.object(evaluate.torch.cuda, "is_available", side_effect=AssertionError("CUDA on import")), \
             patch.object(evaluate.Path, "mkdir", side_effect=AssertionError("mkdir on import")):
            importlib.reload(evaluate)

    def test_subject_statistics_and_seed_order(self):
        seeds, scores = [46, 42, 44, 43, 45], [.5, .7, .6, .8, .9]
        def fake_run(subject, data, seed, epochs, tag, output):
            return {"seed": seed, "final_val_ba": scores[seeds.index(seed)], "all_finite": True}
        with patch.object(evaluate, "_prepare_runtime"), patch.object(evaluate, "_load_subject_data", return_value=None), \
             patch.object(evaluate, "_train_run", side_effect=fake_run) as train:
            result = evaluate.evaluate_subject("S001", seeds, 3, output_dir=self.output)
        self.assertEqual(result["seed_bas"], scores)
        self.assertAlmostEqual(result["mean_ba"], np.mean(scores))
        self.assertAlmostEqual(result["std_ba"], np.std(scores, ddof=1))
        self.assertEqual((result["min_ba"], result["max_ba"]), (.5, .9))
        self.assertEqual([call.args[2] for call in train.call_args_list], seeds)
        self.assertTrue(all(call.args[3] == 3 for call in train.call_args_list))

    def test_all_subjects_dataframe_schema_and_calls(self):
        def fake_subject(subject, seeds, epochs, **kwargs):
            return {"seed_bas": [.4, .8], "mean_ba": .6, "std_ba": float(np.std([.4, .8], ddof=1)),
                    "min_ba": .4, "max_ba": .8}
        with patch.object(evaluate, "_prepare_runtime"), patch.object(evaluate, "discover_subjects", return_value=["S001", "S007"]), \
             patch.object(evaluate, "evaluate_subject", side_effect=fake_subject) as subject:
            frame = evaluate.evaluate_all_subjects([7, 12], 9, output_dir=self.output)
        self.assertEqual(list(frame.columns), ["subject", "seed7_ba", "seed12_ba", "mean_ba", "std_ba", "min_ba", "max_ba"])
        self.assertEqual(subject.call_count, 2)
        self.assertEqual(frame["subject"].tolist(), ["S001", "S007"])
        pd.testing.assert_frame_equal(frame, pd.read_csv(self.output / "run3_seed_summary.csv"))

    def test_cv_reuses_original_folds_and_excludes_run3(self):
        X = np.broadcast_to(np.arange(100, dtype=np.float32)[:, None, None], (100, 8, 1250)).copy()
        y = np.tile([0, 1], 50).astype(np.int64)
        run3 = np.full((10, 8, 1250), 999, dtype=np.float32)
        data = X, y, run3, np.tile([0, 1], 5).astype(np.int64)
        seen = []
        def fake_run(subject, values, seed, epochs, tag, output):
            seen.append(values)
            self.assertEqual(seed, 42)
            self.assertEqual(epochs, 100)
            return {"final_val_ba": .5, "all_finite": True}
        with patch.object(evaluate, "_prepare_runtime"), patch.object(evaluate, "_load_subject_data", return_value=data), \
             patch.object(evaluate, "_train_run", side_effect=fake_run):
            result = evaluate.evaluate_cv("S001", output_dir=self.output)
        self.assertEqual(result["fold_bas"], [.5] * 5)
        self.assertEqual(result["mean_ba"], .5)
        heldout = []
        for values, expected, fold in zip(seen, cv_folds(100), result["folds"]):
            np.testing.assert_array_equal(values[0][:, 0, 0], expected[0])
            np.testing.assert_array_equal(values[2][:, 0, 0], expected[1])
            self.assertFalse(set(fold["train_indices"]) & set(fold["val_indices"]))
            heldout.extend(fold["val_indices"])
        self.assertEqual(sorted(heldout), list(range(100)))

    def test_invalid_parameters_and_cuda_requirement_fail_clearly(self):
        for seeds in ([], [42], [42, 42], [-1, 42], [42, True]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                evaluate.evaluate_subject("S001", seeds, output_dir=self.output)
        with self.assertRaises(ValueError):
            evaluate.evaluate_subject("S001", epochs=0, output_dir=self.output)
        with patch.object(evaluate.torch.cuda, "is_available", return_value=False), self.assertRaisesRegex(RuntimeError, "CUDA"):
            evaluate.evaluate_subject("S001", output_dir=self.output)

    def test_changed_baseline_defaults_cannot_silently_change_protocol(self):
        for name, value in (("BATCH_SIZE", 32), ("LEARNING_RATE", .01)):
            with self.subTest(name=name), patch.object(evaluate, name, value), self.assertRaisesRegex(RuntimeError, "Baseline defaults changed"):
                evaluate._prepare_runtime()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_real_cuda_two_epoch_run_is_finite_and_saves_both_states(self):
        evaluate._prepare_runtime()
        rng = np.random.default_rng(4)
        X = rng.normal(size=(8, 8, 1250)).astype(np.float32)
        y = np.tile([0, 1], 4).astype(np.int64)
        result = evaluate._train_run("synthetic", (X, y, X, y), 43, 2, "smoke", self.output)
        self.assertEqual(len(result["history"]), 2)
        self.assertTrue(result["all_finite"])
        self.assertTrue(np.isfinite([row["train_loss"] for row in result["history"]]).all())
        checkpoint = torch.load(self.output / result["checkpoint"], map_location="cpu", weights_only=True)
        self.assertIn("best_state", checkpoint)
        self.assertIn("last_state", checkpoint)


if __name__ == "__main__":
    unittest.main()
