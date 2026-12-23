"""Causality, exact history semantics, and competition serialization contracts."""

from io import StringIO
import unittest

import numpy as np
import pandas as pd

from ensemble_utils import causal_center, submission_frame, validate_submission


class EnsembleTests(unittest.TestCase):
    def test_history_excludes_current_and_scores_are_not_probabilities(self):
        p = np.array([.9,.9,.9,.9,.9,.8,.7])
        P = np.column_stack([1-p,p])
        predicted,scores,threshold = causal_center(P)
        np.testing.assert_array_equal(predicted[:5],P[:5].argmax(1))
        np.testing.assert_allclose(scores[5],[.1,-.1],atol=1e-15)
        self.assertEqual(predicted[5],0)
        self.assertAlmostEqual(threshold[5],.9)
        self.assertAlmostEqual(threshold[6],np.mean(p[:6]))
        self.assertLess(scores[5,1],0.)

    def test_every_prefix_is_unchanged_when_future_trials_are_appended(self):
        p = np.random.default_rng(42).uniform(.05,.95,40)
        P = np.column_stack([1-p,p])
        full = causal_center(P)
        for end in range(1,len(P)+1):
            prefix = causal_center(P[:end])
            for expected,actual in zip(full,prefix,strict=True):
                np.testing.assert_array_equal(expected[:end],actual)

    def test_invalid_probabilities_and_no_history_leak_between_subjects(self):
        high = np.tile([.1,.9],(40,1))
        low = np.tile([.8,.2],(40,1))
        causal_center(high)
        predicted,_,threshold = causal_center(low)
        self.assertTrue((predicted[:5]==0).all())
        self.assertAlmostEqual(threshold[5],.2)
        with self.assertRaises(ValueError):
            causal_center(np.array([[.2,np.nan]]))

    def test_submission_subject_order_ids_labels_and_csv_roundtrip(self):
        subjects = ["S001","S002","S003","S004","S005","S006","S007","S009","S010","S011","S012","S014","S016","S017","S018","S019","S020"]
        mapping = {s:np.full(40,i%2) for i,s in reversed(list(enumerate(subjects)))}
        frame = submission_frame(mapping)
        self.assertEqual(frame.iloc[0].TARGET,"rest")
        self.assertEqual(frame.iloc[40].TARGET,"move")
        self.assertEqual(frame.iloc[-1].ID,679)
        serialized = frame.to_csv(index=False,lineterminator="\n")
        self.assertTrue(serialized.startswith("ID,TARGET\n0,rest\n"))
        validate_submission(pd.read_csv(StringIO(serialized)))


if __name__=="__main__":
    unittest.main()
