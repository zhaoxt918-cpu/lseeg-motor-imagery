"""Eight-channel PyTorch EEGNet based on Lawhern et al. (2018), Table 2.

Paper: https://arxiv.org/abs/1611.08024
Author reference: https://github.com/vlawhern/arl-eegmodels/blob/master/EEGModels.py
The reference's 64-sample temporal kernel is retained as the requested initial
baseline; sampling-rate-specific tuning is left to the exposed parameters.
"""

from collections import OrderedDict

import torch
from torch import nn


class EEGNet(nn.Module):
    """Accept (batch, 1, 8, time_points) and return unnormalized class logits.

    Defaults implement the EEGNet-8,2 baseline with ordinary elementwise dropout.
    Call apply_max_norm() after optimizer.step() to maintain the paper's spatial
    and classifier weight constraints. Apply softmax only when probabilities
    are needed; CrossEntropyLoss consumes the logits directly.
    """

    def __init__(
        self, time_points=1250, num_classes=2, F1=8, D=2, F2=16,
        kernel_length=64, dropout=0.5,
    ):
        super().__init__()
        sizes = (time_points, num_classes, F1, D, F2, kernel_length)
        if any(not isinstance(size, int) or isinstance(size, bool) or size <= 0 for size in sizes):
            raise ValueError("Dimensions, filter counts, and kernel_length must be positive integers.")
        if time_points < 32:
            raise ValueError("time_points must be at least 32 for the 4x and 8x pooling layers.")
        if num_classes < 2 or not 0 <= dropout < 1:
            raise ValueError("num_classes must be >=2 and dropout must be in [0, 1).")
        self.chans = 8
        self.time_points = time_points
        self.num_classes = num_classes
        self.F1, self.D, self.F2 = F1, D, F2
        self.kernel_length, self.dropout = kernel_length, dropout

        # Explicit asymmetric padding preserves T for both odd and even kernels.
        temporal_left = (kernel_length - 1) // 2
        temporal_right = kernel_length - 1 - temporal_left
        self.block1 = nn.Sequential(OrderedDict([
            ("temporal_pad", nn.ZeroPad2d((temporal_left, temporal_right, 0, 0))),
            ("temporal", nn.Conv2d(1, F1, (1, kernel_length), bias=False)),
            ("temporal_bn", nn.BatchNorm2d(F1, eps=1e-3, momentum=0.01)),
            ("spatial", nn.Conv2d(F1, F1 * D, (8, 1), groups=F1, bias=False)),
            ("spatial_bn", nn.BatchNorm2d(F1 * D, eps=1e-3, momentum=0.01)),
            ("elu", nn.ELU()),
            ("pool", nn.AvgPool2d((1, 4))),
            ("dropout", nn.Dropout(dropout)),
        ]))
        self.block2 = nn.Sequential(OrderedDict([
            ("separable_pad", nn.ZeroPad2d((7, 8, 0, 0))),
            ("depthwise", nn.Conv2d(F1 * D, F1 * D, (1, 16), groups=F1 * D, bias=False)),
            ("pointwise", nn.Conv2d(F1 * D, F2, (1, 1), bias=False)),
            ("bn", nn.BatchNorm2d(F2, eps=1e-3, momentum=0.01)),
            ("elu", nn.ELU()),
            ("pool", nn.AvgPool2d((1, 8))),
            ("dropout", nn.Dropout(dropout)),
        ]))
        self.flat_dim = self._get_flat_dim()
        self.classifier = nn.Linear(self.flat_dim, num_classes)
        self.apply_max_norm()

    def _get_flat_dim(self):
        """Infer feature size without changing BatchNorm statistics or dropout state."""
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                sample = self.block1.temporal.weight.new_zeros(1, 1, 8, self.time_points)
                features = self.block2(self.block1(sample))
                return features.flatten(start_dim=1).shape[1]
        finally:
            self.train(was_training)

    @torch.no_grad()
    def apply_max_norm(self):
        """Constrain each spatial filter to norm 1 and each class vector to 0.25."""
        for weight, maximum in ((self.block1.spatial.weight, 1.0), (self.classifier.weight, 0.25)):
            norms = weight.flatten(start_dim=1).norm(p=2, dim=1, keepdim=True)
            scale = (maximum / norms.clamp_min(1e-12)).clamp(max=1.0)
            weight.mul_(scale.reshape((-1,) + (1,) * (weight.ndim - 1)))

    def forward(self, X):
        expected = (1, 8, self.time_points)
        if X.ndim != 4 or tuple(X.shape[1:]) != expected:
            raise ValueError(f"Expected input shape (batch, {expected[0]}, {expected[1]}, {expected[2]}).")
        features = self.block2(self.block1(X))
        return self.classifier(features.flatten(start_dim=1))
