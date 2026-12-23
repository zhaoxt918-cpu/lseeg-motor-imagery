"""GPU contracts for the approved TimePool architecture and capacity control."""

import unittest
import torch
from torch import nn
from torch.nn import functional as F

from bench_dl_input import FixedHeadWindowEEGNet, TimePool, create_model
from model import EEGNet


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TimePoolTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    def test_branch_is_in_original_pool_slot_and_both_lengths_have_fixed_head(self):
        model = create_model(1750, "fixed_head").cuda().eval()
        self.assertIsInstance(model.block2.pool, TimePool)
        self.assertEqual(list(model.block2._modules)[-2:], ["pool", "dropout"])
        self.assertEqual(model.classifier.in_features, 624)
        self.assertEqual(sum(value.numel() for value in model.parameters()), 2482)
        for points, positions in ((1250, 312), (1750, 437)):
            observed = []
            hook = model.block2.pool.register_forward_pre_hook(lambda module, args: observed.append(args[0].shape[-1]))
            with torch.no_grad():
                output = model(torch.randn(4, 1, 8, points, device="cuda"))
            hook.remove()
            self.assertEqual(observed, [positions])
            self.assertEqual(tuple(output.shape), (4, 2))
            self.assertTrue(bool(torch.isfinite(output).all()))

    def test_short_train_forward_and_backward_match_including_dropout_and_bn(self):
        source = EEGNet().cuda().train()
        adapted = FixedHeadWindowEEGNet().cuda().train()
        adapted.load_state_dict(source.state_dict())
        X = torch.randn(4, 1, 8, 1250, device="cuda")
        y = torch.tensor([0, 1, 0, 1], device="cuda")
        rng = torch.cuda.get_rng_state()
        output = source(X)
        loss = nn.CrossEntropyLoss()(output, y)
        loss.backward()
        torch.cuda.set_rng_state(rng)
        new_output = adapted(X)
        new_loss = nn.CrossEntropyLoss()(new_output, y)
        new_loss.backward()
        self.assertTrue(torch.equal(output, new_output))
        self.assertTrue(torch.equal(loss, new_loss))
        for (name, parameter), (other, counterpart) in zip(source.named_parameters(), adapted.named_parameters()):
            self.assertEqual(name, other)
            self.assertTrue(torch.equal(parameter.grad, counterpart.grad))
        self.assertTrue(all(torch.equal(value, adapted.state_dict()[name]) for name, value in source.state_dict().items()))

    def test_long_branch_directly_adapts_pre_pool_positions_and_native_capacity(self):
        features = torch.randn(4, 16, 1, 437, device="cuda")
        self.assertTrue(torch.equal(TimePool().cuda()(features), F.adaptive_avg_pool2d(features, (1, 39))))
        native = create_model(1750, "native")
        self.assertEqual(native.classifier.in_features, 864)
        self.assertEqual(sum(value.numel() for value in native.parameters()), 2962)


if __name__ == "__main__":
    unittest.main()
