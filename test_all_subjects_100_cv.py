"""Check best-epoch ties, prediction-collapse definitions and smaller CV datasets."""

import unittest

from diagnose_training import cv_folds
from run_all_subjects_100_cv import best_epoch_facts, prediction_collapse_facts


class ExperimentSummaryTests(unittest.TestCase):
    def test_best_epoch_uses_first_tie_and_keeps_late_ties_separate(self):
        facts = best_epoch_facts([{"epoch": 20, "val_ba": .5}, {"epoch": 79, "val_ba": .8},
                                  {"epoch": 85, "val_ba": .8}, {"epoch": 100, "val_ba": .8}])
        self.assertEqual(facts["best_epoch_first"], 79)
        self.assertEqual(facts["best_epoch_last"], 100)
        self.assertFalse(facts["first_best_in_80_100"])
        self.assertTrue(facts["any_best_in_80_100"])

    def test_all_single_class_is_distinct_from_same_class_throughout(self):
        history = [{"epoch": epoch, "train_pred_0": 0, "train_pred_1": 100} for epoch in range(1, 101)]
        self.assertTrue(prediction_collapse_facts(history)["same_single_class_at_every_epoch"])
        history[30].update(train_pred_0=100, train_pred_1=0)
        facts = prediction_collapse_facts(history)
        self.assertTrue(facts["all_epochs_single_class"])
        self.assertFalse(facts["same_single_class_at_every_epoch"])
        history[50].update(train_pred_0=1, train_pred_1=99)
        facts = prediction_collapse_facts(history)
        self.assertEqual(facts["first_mixed_epoch"], 51)
        self.assertEqual(facts["mixed_class_epoch_count"], 1)

    def test_cv_sizes_follow_actual_subject_trial_counts(self):
        for count in (50, 75, 100):
            with self.subTest(count=count):
                heldout = []
                for train, val in cv_folds(count):
                    self.assertEqual(len(train), count * 4 // 5)
                    self.assertEqual(len(val), count // 5)
                    self.assertFalse(set(train) & set(val))
                    heldout.extend(val.tolist())
                self.assertEqual(sorted(heldout), list(range(count)))


if __name__ == "__main__":
    unittest.main()
