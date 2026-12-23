"""Compact EEG Conformer for the prescribed eight-channel V6 comparison.

Architecture inspiration: https://github.com/eeyhsong/EEG-Conformer (TNSRE 2023).
This is an independently implemented, budget-constrained variant: stride15
temporal convolution, two 40-dimensional encoder layers and a single linear
flatten head. No CSP/covariance features or third-party EEG packages are used.
"""

from collections import OrderedDict
import torch
from torch import nn


class EEGConformer(nn.Module):
    def __init__(self, time_points=1750, d_model=40, nhead=5, ff=80, depth=2, dropout=.3):
        super().__init__()
        self.time_points = time_points
        self.chans, self.num_classes = 8, 2
        self.patch_embedding = nn.Sequential(OrderedDict([
            ("temporal", nn.Conv2d(1, d_model, (1, 25), stride=(1, 15), bias=False)),
            ("spatial", nn.Conv2d(d_model, d_model, (8, 1), bias=False)),
            ("bn", nn.BatchNorm2d(d_model, eps=1e-3, momentum=.01)),
            ("activation", nn.ELU()), ("dropout", nn.Dropout(dropout))]))
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=ff,
                                          dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.n_tokens = (time_points - 25) // 15 + 1
        self.flat_dim = self.n_tokens * d_model
        self.classifier = nn.Linear(self.flat_dim, 2)
        self.apply_max_norm()

    @torch.no_grad()
    def apply_max_norm(self):
        for weight, maximum in ((self.patch_embedding.spatial.weight, 1.), (self.classifier.weight, .25)):
            norms = weight.flatten(1).norm(dim=1, keepdim=True)
            scale = (maximum / norms.clamp_min(1e-12)).clamp(max=1.)
            weight.mul_(scale.reshape((-1,) + (1,) * (weight.ndim - 1)))

    def forward(self, X):
        if X.ndim != 4 or tuple(X.shape[1:]) != (1, 8, self.time_points):
            raise ValueError(f"Expected (batch,1,8,{self.time_points}).")
        tokens = self.patch_embedding(X).squeeze(2).transpose(1, 2)
        features = self.encoder(tokens)
        return self.classifier(features.reshape(len(X), -1))
