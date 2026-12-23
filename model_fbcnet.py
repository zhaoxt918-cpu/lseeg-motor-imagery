"""Requested learnable four-scale variance network, without a fixed filter bank.

The model receives already preprocessed V6 EEG. No scipy filtering, CSP,
predefined frequency kernels, max-norm constraint, or dropout is added here.
This implements the architecture specified for this experiment, rather than
claiming to reproduce a published fixed-filter-bank FBCNet implementation.
"""

from collections import OrderedDict

import torch
from torch import nn


class LogVariancePool(nn.Module):
    """Population variance over time; a 1e-6 floor keeps constant inputs finite."""

    def __init__(self, epsilon=1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, X):
        return X.var(dim=-1, correction=0).clamp_min(self.epsilon).log()


class FBCNet(nn.Module):
    """Accept (batch,1,8,1750), concatenate four 8-feature log-variance branches."""

    def __init__(self, time_points=1750):
        super().__init__()
        if not isinstance(time_points, int) or isinstance(time_points, bool) or time_points < 129:
            raise ValueError("time_points must allow at least two outputs of the 128-point convolution.")
        self.chans = 8
        self.time_points = time_points
        self.kernels = (16, 32, 64, 128)
        self.branches = nn.ModuleList([
            nn.Sequential(OrderedDict([
                ("temporal", nn.Conv2d(1, 8, (1, kernel), bias=True, padding=0)),
                ("temporal_bn", nn.BatchNorm2d(8)),
                ("temporal_elu", nn.ELU()),
                ("spatial", nn.Conv2d(8, 8, (8, 1), groups=8, bias=True)),
                ("spatial_bn", nn.BatchNorm2d(8)),
                ("spatial_elu", nn.ELU()),
                ("log_variance", LogVariancePool()),
            ])) for kernel in self.kernels
        ])
        self.classifier = nn.Linear(32, 2)

    def forward_features(self, X):
        if X.ndim != 4 or tuple(X.shape[1:]) != (1, 8, self.time_points):
            raise ValueError(f"Expected (batch,1,8,{self.time_points}) EEG input.")
        return torch.cat([branch(X).squeeze(-1) for branch in self.branches], dim=1)

    def forward(self, X):
        return self.classifier(self.forward_features(X))
