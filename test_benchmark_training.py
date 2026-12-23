"""Focused tests for device comparisons without changing training hyperparameters."""

import unittest

import torch
from torch import nn

from benchmark_training import ReplaySampler, SharedDropoutMasks, batch_orders


class ReplayTests(unittest.TestCase):
    def test_epoch_orders_are_reproducible_complete_permutations(self):
        first, second = batch_orders(100), batch_orders(100)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 20)
        sampler = ReplaySampler(first)
        for epoch, order in enumerate(first):
            sampler.epoch = epoch
            self.assertEqual(sorted(order), list(range(100)))
            self.assertEqual(list(sampler), order)
        self.assertNotEqual(first[0], first[1])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for paired masks")
    def test_shared_masks_and_gradients_match_across_devices(self):
        outputs, gradients, digests = [], [], []
        for device in ("cpu", "cuda:0"):
            model = nn.Sequential(nn.Dropout(.5), nn.Dropout(.5)).to(device)
            X = torch.ones(4, 8, 32, device=device, requires_grad=True)
            with SharedDropoutMasks(model) as replay:
                output = model(X)
                output.sum().backward()
                outputs.append(output.detach().cpu())
                gradients.append(X.grad.cpu())
                digests.append(replay.digest.hexdigest())
                self.assertEqual(replay.calls, 2)
                model.eval()
                torch.testing.assert_close(model(X), X)
                self.assertEqual(replay.calls, 2)
            self.assertTrue(all(not module._forward_hooks for module in model))
        self.assertTrue(torch.equal(outputs[0], outputs[1]))
        self.assertTrue(torch.equal(gradients[0], gradients[1]))
        self.assertEqual(digests[0], digests[1])


if __name__ == "__main__":
    unittest.main()
