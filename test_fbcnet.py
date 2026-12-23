"""Check the specified architecture, stable log variance, and trainable branches."""

import unittest

import torch
from torch import nn

from model_fbcnet import FBCNet, LogVariancePool


class FBCNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        if not torch.cuda.is_available():
            raise RuntimeError("This project experiment requires CUDA.")
        cls.device = torch.device("cuda:0")

    def test_architecture_and_forward(self):
        model = FBCNet().to(self.device).eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2434)
        self.assertLess(sum(p.numel() for p in model.parameters()), 10000)
        self.assertEqual(model.classifier.in_features, 32)
        for branch, k in zip(model.branches, (16, 32, 64, 128), strict=True):
            self.assertEqual(branch.temporal.kernel_size, (1, k))
            self.assertEqual(branch.spatial.kernel_size, (8, 1))
            self.assertEqual(branch.spatial.groups, 8)
            self.assertEqual(branch.temporal.padding, (0, 0))
            self.assertTrue(all(p.requires_grad for p in branch.parameters()))
        with torch.inference_mode():
            X = torch.randn(4, 1, 8, 1750, device=self.device)
            self.assertEqual(model.forward_features(X).shape, (4, 32))
            logits = model(X)
        self.assertEqual(logits.shape, (4, 2))
        self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_population_variance_and_constant_boundary(self):
        X = torch.tensor([[[[0., 2., 4., 6.]]]], device=self.device)
        torch.testing.assert_close(LogVariancePool()(X), torch.tensor([[[5.]]], device=self.device).log())
        for training in (True, False):
            model = FBCNet().to(self.device).train(training)
            output = model(torch.zeros(2, 1, 8, 1750, device=self.device))
            self.assertTrue(bool(torch.isfinite(output).all()))

    def test_all_branches_receive_finite_gradients(self):
        torch.manual_seed(42)
        model = FBCNet().to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.001)
        before = [b.temporal.weight.detach().clone() for b in model.branches]
        loss = nn.CrossEntropyLoss()(model(torch.randn(4, 1, 8, 1750, device=self.device)),
                                     torch.tensor([0, 1, 0, 1], device=self.device))
        loss.backward()
        for branch in model.branches:
            for conv in (branch.temporal, branch.spatial):
                self.assertIsNotNone(conv.weight.grad)
                self.assertTrue(bool(torch.isfinite(conv.weight.grad).all()))
                self.assertGreater(conv.weight.grad.norm().item(), 0.)
        optimizer.step()
        self.assertTrue(all(not torch.equal(old, b.temporal.weight) for old, b in zip(before, model.branches, strict=True)))
        self.assertTrue(all(bool(torch.isfinite(p).all()) for p in model.parameters()))


class FBCNetGateTests(unittest.TestCase):
    def test_predefined_boundaries_and_run3_exclusion(self):
        from evaluate_fbcnet import gate
        self.assertEqual(gate(.75, .752)["status"], "abandon_architecture_change")
        self.assertEqual(gate(.7501, .752)["status"], "keep_compare_with_BC")
        self.assertEqual(gate(.7799, .752)["status"], "keep_compare_with_BC")
        result = gate(.78, .752)
        self.assertEqual(result["status"], "keep_for_cross_architecture_ensemble")
        self.assertFalse(result["Run3_used"])


if __name__ == "__main__":
    unittest.main()
