"""Focused contracts: positives, independent views, and matched fine-tuning."""

import math
import unittest

import torch

from benchmark_training import state_fingerprint
from ssl_utils import ContrastiveEEG, augment_view, fine_optimizer, initialize_classifier, nt_xent


class SSLTests(unittest.TestCase):
    def test_nt_xent_analytic_positive_and_negative_pairs(self):
        vectors = torch.eye(4, requires_grad=True)
        loss = nt_xent(vectors, vectors, .5)
        expected = math.log(math.exp(2.) + 6) - 2.
        self.assertAlmostEqual(float(loss.detach()), expected, places=6)
        self.assertLess(float(loss.detach()), float(nt_xent(vectors, vectors.roll(1, 0)).detach()))
        loss.backward()
        self.assertTrue(bool(torch.isfinite(vectors.grad).all()))

    def test_masks_bands_and_views_are_independent(self):
        torch.manual_seed(42)
        bank = torch.randn(32, 3, 1, 8, 1750)
        indices = torch.arange(32)
        first, meta = augment_view(bank, indices, metadata=True)
        second, other = augment_view(bank, indices, metadata=True)
        self.assertEqual(tuple(first.shape), (32, 1, 8, 1750))
        self.assertTrue(bool(torch.isfinite(first).all()))
        self.assertTrue(bool(((meta["lengths"] >= 40) & (meta["lengths"] <= 60)).all()))
        self.assertTrue(bool(((meta["dropped"].sum(1) >= 1) & (meta["dropped"].sum(1) <= 2)).all()))
        self.assertTrue(torch.equal(first.eq(0).all(-1)[:, 0], meta["dropped"]))
        self.assertTrue(bool(first.masked_select(meta["masked"][:, None, None, :].expand_as(first)).eq(0).all()))
        self.assertFalse(torch.equal(first, second))
        self.assertFalse(torch.equal(meta["starts"], other["starts"]))

    def test_encoder_transfer_keeps_random_head_and_lr_control_matched(self):
        torch.set_num_threads(4)
        pretrain = ContrastiveEEG()
        with torch.no_grad():
            self.assertEqual(tuple(pretrain.encoder(torch.randn(2, 1, 8, 1750)).shape), (2, 624))
            self.assertEqual(tuple(pretrain(torch.randn(2, 1, 8, 1750)).shape), (2, 128))
        control = initialize_classifier(42)
        adapted = initialize_classifier(42, pretrain.encoder.state_dict())
        self.assertTrue(torch.equal(control.classifier.weight, adapted.classifier.weight))
        self.assertTrue(torch.equal(control.classifier.bias, adapted.classifier.bias))
        actual_encoder = {k: v for k, v in adapted.state_dict().items() if k.startswith(("block1.", "block2."))}
        self.assertEqual(state_fingerprint(actual_encoder), state_fingerprint(pretrain.encoder.state_dict()))
        self.assertEqual(sum(p.numel() for p in adapted.parameters()), 2482)
        self.assertEqual(sum(p.numel() for p in pretrain.encoder.parameters()), 1232)
        for model in (control, adapted):
            optimizer = fine_optimizer(model)
            self.assertEqual([group["lr"] for group in optimizer.param_groups], [1e-4, 1e-3])
            self.assertTrue(all(group["weight_decay"] == 0 for group in optimizer.param_groups))


if __name__ == "__main__":
    unittest.main()
