"""Verify EEGNet on CUDA, then run a five-epoch S001 training smoke test."""

import argparse
from pathlib import Path
import random
import unittest

import numpy as np
from sklearn.metrics import balanced_accuracy_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data_utils import load_subject
from model import EEGNet


def require_finite(tensors, stage):
    """Stop the smoke test at the first non-finite output, gradient, or state."""
    for tensor in tensors:
        if tensor is not None and not bool(torch.isfinite(tensor).all()):
            raise FloatingPointError(f"Non-finite tensor detected during {stage}.")


def make_loader(X, y, batch_size, shuffle):
    """Add the singleton model axis while keeping the established run split."""
    if X.shape[1:] != (8, 1250) or y.shape != (len(X),) or not len(X):
        raise ValueError("Expected nonempty (trials, 8, 1250) EEG and matching labels.")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("EEG and labels must be finite.")
    print(f"Model input shape: {(len(X), 1, 8, 1250)}; labels [rest, move]: {np.bincount(y, minlength=2).tolist()}")
    dataset = TensorDataset(torch.from_numpy(X).unsqueeze(1), torch.from_numpy(y))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0, pin_memory=True)


def train_one_epoch(model, loader, optimizer, device):
    """Run one CUDA epoch and report the sample-weighted cross-entropy loss."""
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss, total_samples = 0.0, 0
    for X, y in loader:
        X, y = X.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(X)
        loss = criterion(logits, y)
        require_finite((logits, loss), "training forward/loss")
        loss.backward()
        require_finite((parameter.grad for parameter in model.parameters()), "backward")
        optimizer.step()
        model.apply_max_norm()
        require_finite(model.parameters(), "optimizer update")
        require_finite(model.buffers(), "BatchNorm state")
        total_loss += loss.detach().item() * len(y)
        total_samples += len(y)
    return total_loss / total_samples


@torch.inference_mode()
def evaluate_balanced_accuracy(model, loader, device):
    """Evaluate only the separate Run3 validation set, without updating state."""
    model.eval()
    labels, predictions = [], []
    for X, y in loader:
        logits = model(X.to(device, non_blocking=True))
        require_finite((logits,), "validation forward")
        labels.extend(y.tolist())
        predictions.extend(logits.argmax(dim=1).cpu().tolist())
    score = float(balanced_accuracy_score(labels, predictions))
    if not np.isfinite(score):
        raise FloatingPointError("Validation balanced accuracy is non-finite.")
    return score


def run_short_training(epochs=5, batch_size=16, learning_rate=1e-3, checkpoint=None):
    """Verify CUDA forward, train S001, and save state selected by validation BA."""
    if not torch.cuda.is_available():
        raise RuntimeError("This test requires CUDA; no CPU fallback is used.")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda:0")
    print(f"PyTorch: {torch.__version__}; CUDA runtime: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    config = dict(time_points=1250, num_classes=2, F1=8, D=2, F2=16, kernel_length=64, dropout=0.5)
    model = EEGNet(**config).to(device)
    model.eval()
    with torch.inference_mode():
        sample = torch.randn(4, 1, 8, 1250, device=device)
        output = model(sample)
        require_finite((output,), "random-input forward")
    if tuple(output.shape) != (4, 2):
        raise AssertionError(f"Unexpected output shape: {tuple(output.shape)}")
    print(model)
    print(f"Random forward: {tuple(sample.shape)} -> {tuple(output.shape)}; device={output.device}; isfinite=True")
    print(f"Total parameters: {sum(parameter.numel() for parameter in model.parameters())}")
    print(f"Automatically inferred flat_dim: {model.flat_dim}")

    X_train, y_train, X_val, y_val = load_subject("S001")
    print("Training: S001 Run1+Run2; validation: Run3; no cross-validation reshuffle.")
    train_loader = make_loader(X_train, y_train, batch_size, shuffle=True)
    val_loader = make_loader(X_val, y_val, batch_size, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history, best_state = [], None
    best_ba, best_epoch, stale_epochs = -float("inf"), 0, 0
    patience = 20
    for epoch in range(1, epochs + 1):
        loss = train_one_epoch(model, train_loader, optimizer, device)
        val_ba = evaluate_balanced_accuracy(model, val_loader, device)
        if not np.isfinite(loss):
            raise FloatingPointError(f"Non-finite epoch loss at epoch {epoch}.")
        history.append({"epoch": epoch, "train_loss": loss, "val_balanced_accuracy": val_ba})
        print(f"Epoch {epoch}/{epochs}: train_loss={loss:.6f}, val_balanced_accuracy={val_ba:.4f}, all_finite=True", flush=True)
        if val_ba > best_ba:
            best_ba, best_epoch, stale_epochs = val_ba, epoch, 0
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            print(f"Early stopping: no validation BA improvement for {patience} epochs.")
            break

    checkpoint = Path(checkpoint) if checkpoint else Path(__file__).resolve().parent / "checkpoints" / "S001_eegnet_smoke_best.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"best_state": best_state, "model_config": config, "best_epoch": best_epoch,
                "val_balanced_accuracy": best_ba, "history": history, "subject": "S001",
                "label_map": {"rest": 0, "move": 1}}, checkpoint)
    torch.cuda.synchronize()
    print(f"Completed {len(history)} epochs; losses/outputs/gradients/parameters finite.")
    print(f"Best validation BA: {best_ba:.4f} at epoch {best_epoch}; saved: {checkpoint}")
    return history


class EEGNetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise RuntimeError("EEGNet tests require a CUDA GPU.")
        cls.device = torch.device("cuda:0")
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def test_gpu_forward_and_eight_channel_spatial_convolution(self):
        model = EEGNet().to(self.device).eval()
        with torch.inference_mode():
            output = model(torch.randn(4, 1, 8, 1250, device=self.device))
        self.assertEqual(tuple(output.shape), (4, 2))
        self.assertEqual(output.device.type, "cuda")
        self.assertTrue(bool(torch.isfinite(output).all()))
        self.assertEqual(model.block1.spatial.kernel_size, (8, 1))
        self.assertEqual(model.block1.spatial.groups, model.F1)

    def test_time_length_and_filter_counts_adapt_the_head(self):
        flat_dims = []
        for points, kernel in ((256, 64), (1000, 31), (1250, 64), (1279, 63)):
            with self.subTest(points=points, kernel=kernel):
                model = EEGNet(time_points=points, F1=4, D=3, F2=10, kernel_length=kernel, dropout=.25).to(self.device).eval()
                with torch.inference_mode():
                    output = model(torch.randn(2, 1, 8, points, device=self.device))
                self.assertEqual(tuple(output.shape), (2, 2))
                self.assertEqual(model.block1.spatial.groups, 4)
                self.assertEqual(model.block1.spatial.out_channels, 12)
                self.assertEqual(model.block2.depthwise.groups, 12)
                flat_dims.append(model.classifier.in_features)
        self.assertNotEqual(flat_dims[0], flat_dims[2])

    def test_flat_dim_probe_preserves_batchnorm_state(self):
        model = EEGNet()
        self.assertTrue(model.training)
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                self.assertEqual(module.num_batches_tracked.item(), 0)
                torch.testing.assert_close(module.running_mean, torch.zeros_like(module.running_mean))
                torch.testing.assert_close(module.running_var, torch.ones_like(module.running_var))

    def test_gpu_backward_and_optimizer_update(self):
        model = EEGNet().to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        before = model.block1.temporal.weight.detach().clone()
        logits = model(torch.randn(4, 1, 8, 1250, device=self.device))
        loss = nn.CrossEntropyLoss()(logits, torch.tensor([0, 1, 0, 1], device=self.device))
        loss.backward()
        require_finite((parameter.grad for parameter in model.parameters()), "unit-test backward")
        self.assertIsNotNone(model.block1.spatial.weight.grad)
        optimizer.step()
        model.apply_max_norm()
        require_finite(model.parameters(), "unit-test update")
        self.assertFalse(torch.equal(before, model.block1.temporal.weight))

    def test_max_norm_constraints(self):
        model = EEGNet().to(self.device)
        with torch.no_grad():
            model.block1.spatial.weight.fill_(10)
            model.classifier.weight.fill_(10)
        model.apply_max_norm()
        self.assertLessEqual(model.block1.spatial.weight.flatten(1).norm(dim=1).max().item(), 1 + 1e-6)
        self.assertLessEqual(model.classifier.weight.norm(dim=1).max().item(), .25 + 1e-6)

    def test_invalid_input_and_too_short_configuration(self):
        with self.assertRaises(ValueError):
            EEGNet(time_points=31)
        model = EEGNet().to(self.device)
        for shape in ((4, 1, 64, 1250), (4, 8, 1250), (4, 1, 8, 1000)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                model(torch.zeros(shape, device=self.device))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("epochs, batch-size, and learning-rate must be positive and finite.")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(EEGNetTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    run_short_training(args.epochs, args.batch_size, args.learning_rate, args.checkpoint)


if __name__ == "__main__":
    main()
