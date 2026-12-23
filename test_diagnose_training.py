"""Checks for diagnostic evaluation isolation and requested CV splitting."""

import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from benchmark_training import batch_orders, state_fingerprint
from diagnose_training import cv_folds, epoch_orders, evaluate_training_set
from model import EEGNet


class DiagnosticTests(unittest.TestCase):
    def test_extended_batch_schedule_keeps_original_first20(self):
        self.assertEqual(epoch_orders(100, 100)[:20], batch_orders(100))

    def test_cv_has_disjoint_80_20_splits_and_each_trial_is_heldout_once(self):
        heldout = []
        for train, val in cv_folds(100):
            self.assertEqual(len(train), 80)
            self.assertEqual(len(val), 20)
            self.assertFalse(set(train) & set(val))
            self.assertEqual(set(train) | set(val), set(range(100)))
            heldout.extend(val.tolist())
        self.assertEqual(sorted(heldout), list(range(100)))
        for first, second in zip(cv_folds(100), cv_folds(100)):
            np.testing.assert_array_equal(first[1], second[1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_training_evaluation_does_not_update_state_or_rng(self):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        device = torch.device("cuda:0")
        model = EEGNet().to(device).train()
        loader = DataLoader(TensorDataset(torch.randn(4, 1, 8, 1250), torch.tensor([0, 1, 0, 1])), batch_size=2)
        state = state_fingerprint(model.state_dict())
        cpu_rng, gpu_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
        score, counts = evaluate_training_set(model, loader, device)
        self.assertTrue(np.isfinite(score))
        self.assertEqual(sum(counts), 4)
        self.assertEqual(state, state_fingerprint(model.state_dict()))
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(gpu_rng, torch.cuda.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
