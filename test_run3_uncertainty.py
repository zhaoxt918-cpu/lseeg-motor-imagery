"""Checks for repeated-seed isolation and fixed-two-class bootstrap semantics."""

import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from benchmark_training import batch_orders, seed_everything, state_fingerprint
from diagnose_training import epoch_orders, evaluate_class_details, seed_run
from model import EEGNet
from run_run3_uncertainty import paired_bootstrap, stability_facts


class UncertaintyTests(unittest.TestCase):
    def test_seed42_preserves_previous_initialization_and_orders(self):
        seed_everything()
        old = state_fingerprint(EEGNet().state_dict())
        seed_run(42)
        self.assertEqual(old, state_fingerprint(EEGNet().state_dict()))
        self.assertEqual(epoch_orders(100, 20, seed=42), batch_orders(100))
        seed_run(43)
        self.assertNotEqual(old, state_fingerprint(EEGNet().state_dict()))
        self.assertNotEqual(epoch_orders(100, 20, seed=42), epoch_orders(100, 20, seed=43))

    def test_bootstrap_missing_class_is_undefined_in_fixed_binary_ba(self):
        result = paired_bootstrap([0] * 9 + [1], [1] * 10, draws=1000, seed=19)
        ordinary = result["summary"]["ordinary"]
        self.assertGreater(ordinary["missing_class_draws"], 0)
        self.assertEqual(ordinary["valid_two_class_draws"] + ordinary["missing_class_draws"], 1000)
        self.assertEqual([ordinary[key] for key in ("p2_5", "p50", "p97_5")], [.5] * 3)
        stratified = result["summary"]["stratified"]
        self.assertEqual(stratified["valid_two_class_draws"], 1000)
        self.assertEqual(stratified["missing_class_draws"], 0)
        for row in result["draws"]:
            self.assertEqual(row["BA"] is None, row["true_0"] == 0 or row["true_1"] == 0)
            if row["method"] == "stratified":
                self.assertEqual((row["true_0"], row["true_1"]), (9, 1))

    def test_paired_perfect_and_inverted_predictions(self):
        labels = [0] * 5 + [1] * 5
        for predictions, expected in ((labels, 1), ([1 - label for label in labels], 0)):
            result = paired_bootstrap(labels, predictions, draws=100, seed=3)
            for method in result["summary"].values():
                self.assertEqual([method[key] for key in ("p2_5", "p50", "p97_5")], [expected] * 3)
            self.assertEqual(result, paired_bootstrap(labels, predictions, draws=100, seed=3))

    def test_sustained_both_predictions_does_not_imply_both_correct(self):
        rows = [{"epoch": i, "train_pred_0": a, "train_pred_1": b,
                 "train_recall_0": r0, "train_recall_1": r1, "train_ba": (r0 + r1) / 2}
                for i, (a, b, r0, r1) in enumerate(((2, 2, 0, 0), (0, 4, 0, 1),
                                                    (2, 2, 0, .5), (2, 2, .5, .5)), 1)]
        facts = stability_facts(rows)
        self.assertEqual(facts["first_both_predictions_epoch"], 1)
        self.assertEqual(facts["both_predictions_sustained_from"], 3)
        self.assertEqual(facts["both_classes_correct_sustained_from"], 4)
        rows[-1]["train_recall_0"] = 0
        self.assertIsNone(stability_facts(rows)["both_classes_correct_sustained_from"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_detailed_evaluation_preserves_state_rng_and_confusion_totals(self):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        device = torch.device("cuda:0")
        model = EEGNet().to(device).train()
        loader = DataLoader(TensorDataset(torch.randn(4, 1, 8, 1250), torch.tensor([0, 1, 0, 1])), batch_size=2)
        before = state_fingerprint(model.state_dict())
        cpu_rng, gpu_rng = torch.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
        details = evaluate_class_details(model, loader, device)
        self.assertEqual(details["truth"], [0, 1, 0, 1])
        np.testing.assert_array_equal(np.array(details["confusion_matrix"]).sum(axis=1), [2, 2])
        self.assertEqual(details["ba"], (details["recall_0"] + details["recall_1"]) / 2)
        self.assertEqual(before, state_fingerprint(model.state_dict()))
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(gpu_rng, torch.cuda.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
