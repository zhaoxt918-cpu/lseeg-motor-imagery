"""Verify label-free causal adaptation, FIFO bounds, and source isolation on GPU."""

from copy import deepcopy
import inspect
import unittest
from unittest.mock import patch

import numpy as np
import torch

import evaluate
from model import EEGNet


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class PLTATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def setUp(self):
        torch.manual_seed(81)
        self.model = EEGNet().to("cuda")
        # Deliberately asymmetric predictions exercise a nonzero entropy update.
        with torch.no_grad():
            self.model.classifier.bias.copy_(torch.tensor([1., -1.], device="cuda"))
        self.X = np.random.default_rng(17).normal(size=(7, 8, 1250)).astype(np.float32)
        self.config = evaluate.PLTAConfig(bank_size=3)

    def test_baseline_equals_original_forward_without_source_mutation(self):
        initial = {name: value.clone() for name, value in self.model.state_dict().items()}
        flags = [(module, module.training) for module in self.model.modules()]
        expected_model = deepcopy(self.model).eval()
        with torch.no_grad():
            expected = np.stack([expected_model(torch.tensor(row[None, None], device="cuda")).softmax(-1)[0].cpu().numpy()
                                 for row in self.X])
        result = evaluate.predict_trials(self.model, self.X)
        np.testing.assert_array_equal(result["probabilities"], expected)
        self.assertEqual(result["steps"], 0)
        self.assertEqual(result["changed_state_keys"], [])
        self.assertTrue(all(torch.equal(value, initial[name]) for name, value in self.model.state_dict().items()))
        self.assertTrue(all(module.training == flag for module, flag in flags))

    def test_fifo_one_step_only_head_and_caller_state_flags_rng_unchanged(self):
        initial = {name: value.clone() for name, value in self.model.state_dict().items()}
        flags = [(value, value.requires_grad) for value in self.model.parameters()]
        original_X = self.X.copy()
        rng_before = torch.random.get_rng_state().clone()
        cuda_rng_before = torch.cuda.get_rng_state().clone()
        with patch.object(evaluate, "train_diagnostic", side_effect=AssertionError("Source training forbidden")), \
             patch.object(evaluate, "load_data", side_effect=AssertionError("Source data forbidden")):
            result = evaluate.predict_trials(self.model, self.X, mode="plta", config=self.config)
        self.assertEqual(result["steps"], 7)
        self.assertEqual([row["steps"] for row in result["history"]], [1] * 7)
        self.assertEqual([row["bank_size"] for row in result["history"]], [1, 2, 3, 3, 3, 3, 3])
        self.assertEqual([row["bank_first_trial"] for row in result["history"]], [1, 1, 1, 2, 3, 4, 5])
        self.assertEqual(set(result["changed_state_keys"]), {"classifier.weight", "classifier.bias"})
        self.assertTrue(all(torch.equal(value, initial[name]) for name, value in self.model.state_dict().items()))
        self.assertTrue(self.model.training)
        self.assertTrue(all(value.requires_grad == flag and value.grad is None for value, flag in flags))
        self.assertTrue(torch.equal(torch.random.get_rng_state(), rng_before))
        self.assertTrue(torch.equal(torch.cuda.get_rng_state(), cuda_rng_before))
        np.testing.assert_array_equal(self.X, original_X)
        self.assertTrue(result["all_finite"])
        self.assertTrue(np.isfinite(result["probabilities"]).all())
        np.testing.assert_allclose(result["probabilities"].sum(axis=1), 1., atol=1e-7)
        self.assertTrue(all(row["head_step_norm"] > 0 for row in result["history"]))

    def test_prefix_causality_and_new_call_reset(self):
        prefix = evaluate.predict_trials(self.model, self.X[:4], mode="plta", config=self.config)
        full = evaluate.predict_trials(self.model, self.X, mode="plta", config=self.config)
        altered_future = self.X.copy()
        altered_future[4:] *= -3
        changed = evaluate.predict_trials(self.model, altered_future, mode="plta", config=self.config)
        np.testing.assert_array_equal(prefix["probabilities"], full["probabilities"][:4])
        np.testing.assert_array_equal(prefix["probabilities"], changed["probabilities"][:4])
        self.assertEqual(prefix["history"], full["history"][:4])
        repeat = evaluate.predict_trials(self.model, self.X, mode="plta", config=self.config)
        np.testing.assert_array_equal(full["probabilities"], repeat["probabilities"])
        self.assertEqual(full["history"], repeat["history"])

    def test_neighbor_confidence_downweights_uncertainty_and_disagreement(self):
        features = torch.ones(2, self.model.flat_dim, device="cuda")
        uniform = torch.full((2, 2), .5, device="cuda")
        _, low = evaluate._tta_confidence(features, uniform, self.config)
        high_p = torch.tensor([[.99, .01], [.99, .01]], device="cuda")
        _, high = evaluate._tta_confidence(features, high_p, self.config)
        opposed = torch.tensor([[.99, .01], [.01, .99]], device="cuda")
        _, conflict = evaluate._tta_confidence(features, opposed, self.config)
        self.assertTrue(bool((high > .9).all()))
        self.assertTrue(bool((low < 1e-6).all()))
        self.assertTrue(bool((conflict < 1e-6).all()))
        self.assertFalse(high.requires_grad)

    def test_singleton_warmup_has_finite_nonzero_gradient_and_invariance(self):
        self.model.eval().requires_grad_(False)
        self.model.classifier.requires_grad_(True)
        features = torch.ones(1, self.model.flat_dim, device="cuda")
        loss, details = evaluate._tta_objective(self.model, features, -features, self.config)
        self.assertFalse(details["diversity_active"])
        self.assertEqual(details["loss_diversity"], 0.)
        self.assertGreater(details["loss_conditional_entropy"], 0.)
        self.assertGreater(details["js_divergence"], 0.)
        loss.backward()
        self.assertTrue(all(value.grad is not None and bool(torch.isfinite(value.grad).all())
                            for value in self.model.classifier.parameters()))
        self.assertGreater(float(self.model.classifier.bias.grad.norm()), 0.)
        self.assertTrue(all(value.grad is None for name, value in self.model.named_parameters()
                            if not name.startswith("classifier.")))

    def test_labels_cannot_enter_api_and_no_grad_context_still_allows_adaptation(self):
        self.assertNotIn("y", inspect.signature(evaluate.predict_trials).parameters)
        with self.assertRaises(TypeError):
            evaluate.predict_trials(self.model, self.X, y=np.ones(len(self.X)))
        with torch.no_grad():
            result = evaluate.predict_trials(self.model, self.X[:1], mode="plta")
        self.assertEqual(result["steps"], 1)
        with torch.inference_mode(), self.assertRaisesRegex(RuntimeError, "gradients"):
            evaluate.predict_trials(self.model, self.X[:1], mode="plta")

    def test_nonfinite_invalid_input_and_config_rejected(self):
        for value in (np.nan, np.inf):
            invalid = self.X.copy()
            invalid[0, 0, 0] = value
            with self.assertRaisesRegex(ValueError, "finite"):
                evaluate.predict_trials(self.model, invalid, mode="plta")
        for invalid in (self.X.astype(np.float64), self.X[:, :7], self.X[:, :, :750]):
            with self.assertRaises(ValueError):
                evaluate.predict_trials(self.model, invalid, mode="plta")
        for kwargs in ({"bank_size": 0}, {"lr": 0}, {"noise_std": np.nan}, {"neighbor_mix": 1.1}, {"seed": -1}):
            with self.assertRaises(ValueError):
                evaluate.PLTAConfig(**kwargs)
        with self.assertRaises(ValueError):
            evaluate.predict_trials(self.model, self.X, mode="unknown")


if __name__ == "__main__":
    unittest.main()
