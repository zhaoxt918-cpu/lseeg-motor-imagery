"""Parameter caps, finite CUDA optimization and causal TCN contracts."""

import unittest
import torch
from torch import nn

from bench_dl_architectures import ARCHITECTURES, make_model
from model_atcnet import CausalTCNBlock


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class ArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def test_parameter_caps_forward_backward_and_adam_wd(self):
        counts = {}
        for name in ARCHITECTURES:
            with self.subTest(architecture=name):
                torch.manual_seed(42)
                model = make_model(name).cuda().train()
                counts[name] = sum(value.numel() for value in model.parameters())
                output = model(torch.randn(4, 1, 8, 1750, device="cuda"))
                self.assertEqual(tuple(output.shape), (4, 2))
                loss = nn.CrossEntropyLoss()(output, torch.tensor([0,1,0,1], device="cuda"))
                self.assertTrue(bool(torch.isfinite(loss)))
                optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.01)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                self.assertTrue(all(value.grad is not None and bool(torch.isfinite(value.grad).all())
                                    for value in model.parameters()))
                optimizer.step()
                model.apply_max_norm()
                self.assertTrue(all(bool(torch.isfinite(value).all()) for value in model.state_dict().values()))
        self.assertEqual(counts["EEGNet"], 2482)
        self.assertLessEqual(counts["EEGConformer"], 50000)
        self.assertGreaterEqual(counts["ATCNet"], 50000)
        self.assertLessEqual(counts["ATCNet"], 100000)
        print("Verified parameter counts:", counts)

    def test_conformer_specification_and_atc_sliding_branches(self):
        conformer = make_model("EEGConformer")
        self.assertEqual(conformer.patch_embedding.temporal.kernel_size, (1,25))
        self.assertEqual(conformer.patch_embedding.temporal.stride, (1,15))
        self.assertEqual(len(conformer.encoder.layers), 2)
        self.assertEqual(conformer.encoder.layers[0].self_attn.num_heads, 5)
        self.assertEqual(conformer.encoder.layers[0].linear1.out_features, 80)
        atc = make_model("ATCNet")
        self.assertEqual(len(atc.windows), 3)
        self.assertNotEqual(id(atc.windows[0].attention), id(atc.windows[1].attention))
        self.assertEqual(atc.frontend.spatial.kernel_size, (8,1))

    def test_tcn_eval_prefix_is_causal(self):
        block = CausalTCNBlock(dilation=2).cuda().eval()
        X = torch.randn(2,32,29,device="cuda")
        altered = X.clone()
        altered[...,15:] += 10
        with torch.no_grad():
            torch.testing.assert_close(block(X)[...,:15], block(altered)[...,:15], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
