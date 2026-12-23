"""Prove block coverage/complements and preserve the baseline training budget."""

import unittest
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import KFold

from run_time_block_cv import protocol, time_block_folds
import train_multiview as baseline


class TimeBlockTests(unittest.TestCase):
    def test_contiguous_coverage_and_complements(self):
        for n in (50, 75, 100, 103):
            actual = list(time_block_folds(n))
            expected = list(KFold(n_splits=5, shuffle=False).split(np.arange(n)))
            seen = np.zeros(n, dtype=int)
            for (train, val), (et, ev) in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(train, et)
                np.testing.assert_array_equal(val, ev)
                np.testing.assert_array_equal(np.diff(val), np.ones(len(val) - 1))
                self.assertEqual(len(np.intersect1d(train, val)), 0)
                np.testing.assert_array_equal(np.sort(np.r_[train, val]), np.arange(n))
                seen[val] += 1
            np.testing.assert_array_equal(seen, np.ones(n))
            # The user requested the other four blocks, including future trials.
            self.assertIn(n - 1, actual[0][0])

    def test_training_defaults_unchanged(self):
        before, after = baseline.protocol(), protocol()
        for key in ("lr", "weight_decay", "batch_size", "epochs", "seeds", "views", "parameters",
                    "head_features", "optimizer", "early_stopping", "max_norm_spatial", "max_norm_head"):
            self.assertEqual(before[key], after[key])
        self.assertFalse(after["split_shuffle"])
        self.assertTrue(after["training_batch_shuffle"])
        self.assertFalse(after["Run3_accessed"])

    def test_lb_rule_records_score_source_and_checks_both_sides(self):
        from analyze_time_block_cv import lb_decision
        with patch("analyze_time_block_cv._save_json"):
            missing = lb_decision(.72, .761, None, "not supplied")
            self.assertFalse(missing["protocol_adopted"])
            reference = lb_decision(.72, .761, .72, "task reference", "task_reference")
            self.assertTrue(reference["protocol_adopted"])
            self.assertFalse(reference["matching_BC_LB_confirmed"])
            self.assertEqual(reference["LB_score_scope"], "task_reference")
            for score in (.70, .72, .74):
                self.assertTrue(lb_decision(.72, .761, score, "current BC")["protocol_adopted"])
            self.assertEqual(lb_decision(.72, .761, .75, "current BC")["status"],
                             "gap_between_2_and_4_points")
            for score in (.68, .76):
                self.assertEqual(lb_decision(.72, .761, score, "current BC")["status"],
                                 "additional_session_difference_to_investigate")


if __name__ == "__main__":
    unittest.main()
