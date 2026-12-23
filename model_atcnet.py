"""Compact attention temporal convolutional network for eight-channel V6 EEG.

Architecture inspiration: https://github.com/Altaheri/EEG-ATCNet (TII 2023).
Shared temporal/spatial convolution -> three shifted feature windows -> per-
window MHA and dilated causal residual TCN -> last-feature linear classifiers;
average logits. The 3-window, 32-feature configuration is frozen for 50k-100k
parameters, rather than reproducing the larger original model/training recipe.
"""

from collections import OrderedDict
import torch
from torch import nn
from torch.nn import functional as F


class CausalTCNBlock(nn.Module):
    def __init__(self, channels=32, kernel=4, dilation=1, dropout=.3):
        super().__init__()
        self.left_padding = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.conv2 = nn.Conv1d(channels, channels, kernel, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels, eps=1e-3, momentum=.01)
        self.bn2 = nn.BatchNorm1d(channels, eps=1e-3, momentum=.01)
        self.activation = nn.ELU()
        self.dropout1, self.dropout2 = nn.Dropout(dropout), nn.Dropout(dropout)

    def forward(self, X):
        values = self.dropout1(self.activation(self.bn1(self.conv1(F.pad(X, (self.left_padding, 0))))))
        values = self.dropout2(self.activation(self.bn2(self.conv2(F.pad(values, (self.left_padding, 0))))))
        return self.activation(X + values)


class AttentionTCNWindow(nn.Module):
    def __init__(self, features=32, nhead=4, dropout=.3):
        super().__init__()
        self.norm = nn.LayerNorm(features)
        self.attention = nn.MultiheadAttention(features, nhead, dropout=dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.tcn = nn.Sequential(CausalTCNBlock(features, dilation=1, dropout=dropout),
                                 CausalTCNBlock(features, dilation=2, dropout=dropout))
        self.classifier = nn.Linear(features, 2)

    def forward(self, X):
        normalized = self.norm(X)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        sequence = X + self.attention_dropout(attended)
        features = self.tcn(sequence.transpose(1, 2))
        return self.classifier(features[:, :, -1])


class ATCNet(nn.Module):
    def __init__(self, time_points=1750, n_windows=3, dropout=.3):
        super().__init__()
        self.time_points, self.n_windows = time_points, n_windows
        self.chans, self.num_classes = 8, 2
        self.frontend = nn.Sequential(OrderedDict([
            ("pad1", nn.ZeroPad2d((31, 32, 0, 0))),
            ("temporal1", nn.Conv2d(1, 16, (1, 64), bias=False)),
            ("bn1", nn.BatchNorm2d(16, eps=1e-3, momentum=.01)),
            ("spatial", nn.Conv2d(16, 32, (8, 1), groups=16, bias=False)),
            ("bn2", nn.BatchNorm2d(32, eps=1e-3, momentum=.01)),
            ("elu1", nn.ELU()), ("pool1", nn.AvgPool2d((1, 8))), ("dropout1", nn.Dropout(dropout)),
            ("pad2", nn.ZeroPad2d((7, 8, 0, 0))),
            ("temporal2", nn.Conv2d(32, 32, (1, 16), bias=False)),
            ("bn3", nn.BatchNorm2d(32, eps=1e-3, momentum=.01)),
            ("elu2", nn.ELU()), ("pool2", nn.AvgPool2d((1, 7))), ("dropout2", nn.Dropout(dropout))]))
        self.windows = nn.ModuleList([AttentionTCNWindow(dropout=dropout) for _ in range(n_windows)])
        self.apply_max_norm()

    @torch.no_grad()
    def apply_max_norm(self):
        weights = [(self.frontend.spatial.weight, 1.)] + [(window.classifier.weight, .25) for window in self.windows]
        for weight, maximum in weights:
            norms = weight.flatten(1).norm(dim=1, keepdim=True)
            scale = (maximum / norms.clamp_min(1e-12)).clamp(max=1.)
            weight.mul_(scale.reshape((-1,) + (1,) * (weight.ndim - 1)))

    def forward(self, X):
        if X.ndim != 4 or tuple(X.shape[1:]) != (1, 8, self.time_points):
            raise ValueError(f"Expected (batch,1,8,{self.time_points}).")
        sequence = self.frontend(X).squeeze(2).transpose(1, 2)
        length = sequence.shape[1] - self.n_windows + 1
        if length < 1:
            raise ValueError("Feature sequence is too short for the shifted windows.")
        logits = [window(sequence[:, index:index + length]) for index, window in enumerate(self.windows)]
        return torch.stack(logits, dim=0).mean(dim=0)
