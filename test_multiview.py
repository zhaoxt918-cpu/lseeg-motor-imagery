"""Input equivalence, raw-window isolation, constant capacity and fixed gates."""

import unittest

import numpy as np
import torch

from bench_dl_input import FixedHeadWindowEEGNet
from multiview_utils import preprocess_view, select_views
from preprocess import zscore_per_trial
from preprocess_v2 import InputVariant, common_average_reference, forward_bandpass, preprocess_variant


class MultiviewTests(unittest.TestCase):
    def test_A_is_exact_fixed_V6_and_C_filters_its_own_raw_window(self):
        raw=np.random.default_rng(42).normal(size=(3,8,1750)).astype(np.float32)
        raw+=np.arange(8,dtype=np.float32)[None,:,None]*10000
        expected=preprocess_variant(raw,InputVariant(2.,car=True,forward=True,initial_state="steady"))
        np.testing.assert_array_equal(preprocess_view(raw,"A"),expected)
        short=raw[...,500:]
        expected_short=zscore_per_trial(forward_bandpass(common_average_reference(short),8,30,initial_state="steady").astype(np.float32))
        np.testing.assert_array_equal(preprocess_view(short,"C"),expected_short)
        self.assertFalse(np.array_equal(preprocess_view(short,"C"),expected[...,500:]))
        self.assertEqual(preprocess_view(raw,"B").shape,(3,8,1750))

    def test_both_input_lengths_keep_2482_parameters_and_624_features(self):
        torch.set_num_threads(4)
        model=FixedHeadWindowEEGNet().eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()),2482)
        self.assertEqual(model.classifier.in_features,624)
        with torch.no_grad():
            for length in (1250,1750):
                self.assertEqual(tuple(model(torch.randn(2,1,8,length)).shape),(2,2))

    def test_frozen_selection_boundaries_and_contribution_pair(self):
        values={"ABC":.78,"AB":.77,"AC":.79,"BC":.76}
        self.assertEqual(select_views(values)["selected"],"ABC")
        values["ABC"]=.77
        self.assertEqual(select_views(values)["selected"],"AC")
        values["ABC"]=.75
        self.assertIsNone(select_views(values)["selected"])


if __name__=="__main__":
    unittest.main()
