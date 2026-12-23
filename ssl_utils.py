"""EEG-only SimCLR components; no labels enter the contrastive objective."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench_dl_input import FixedHeadWindowEEGNet
from preprocess_v2 import forward_bandpass


SUBBANDS = ((8., 15.), (12., 20.), (20., 30.))


class EEGEncoder(nn.Module):
    """Exact existing EEGNet blocks, including TimePool, flattened to 624."""
    def __init__(self):
        super().__init__()
        network = FixedHeadWindowEEGNet()
        self.block1, self.block2 = network.block1, network.block2

    def forward(self, X):
        return self.block2(self.block1(X)).flatten(1)


class ContrastiveEEG(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = EEGEncoder()
        self.projector = nn.Sequential(nn.Linear(624, 256), nn.ReLU(), nn.Linear(256, 128))

    def forward(self, X):
        return self.projector(self.encoder(X))

    @torch.no_grad()
    def apply_max_norm(self):
        weight = self.encoder.block1.spatial.weight
        norms = weight.flatten(1).norm(dim=1, keepdim=True)
        weight.mul_((1. / norms.clamp_min(1e-12)).clamp(max=1.).reshape(-1, 1, 1, 1))


def nt_xent(first, second, temperature=.5):
    """Both view directions; exclude self, retain the positive in denominator."""
    if first.shape != second.shape or first.ndim != 2 or len(first) < 2:
        raise ValueError("NT-Xent requires two matching batches with at least two trials.")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    n = len(first)
    features = F.normalize(torch.cat((first, second)), p=2, dim=1, eps=1e-8)
    logits = features @ features.T / temperature
    logits = logits.masked_fill(torch.eye(2 * n, device=features.device, dtype=torch.bool), -torch.inf)
    targets = (torch.arange(2 * n, device=features.device) + n) % (2 * n)
    return F.cross_entropy(logits, targets)


def make_band_bank(X):
    """Re-filter V6 inputs deterministically; random band selection is online.

    Each subband uses forward 6th-order Butterworth with independent steady
    initialization. There is no second z-score or normalization after augmentation.
    """
    bank = np.stack([forward_bandpass(X, low, high, initial_state="steady").astype(np.float32)
                     for low, high in SUBBANDS], axis=1)
    if not np.isfinite(bank).all():
        raise FloatingPointError("Subband bank contains nonfinite data.")
    return torch.from_numpy(bank).unsqueeze(2)


def augment_view(bank, indices, *, metadata=False):
    """Per-trial random subband -> Gaussian noise -> time/channel masks.

    Masking follows noise so the masked segments/dropped channels remain zero.
    The two calls for a contrastive pair independently draw all random choices.
    """
    count, length = len(indices), bank.shape[-1]
    device = bank.device
    bands = torch.randint(0, len(SUBBANDS), (count,), device=device)
    X = bank[indices, bands].clone()
    X += .1 * torch.randn_like(X)
    lengths = torch.randint(40, 61, (count, 10), device=device)
    starts = (torch.rand(count, 10, device=device) * (length - lengths + 1)).long()
    times = torch.arange(length, device=device)[None, :]
    masked = torch.zeros(count, length, device=device, dtype=torch.bool)
    for segment in range(10):
        masked |= (times >= starts[:, segment, None]) & (times < (starts + lengths)[:, segment, None])
    X.masked_fill_(masked[:, None, None, :], 0.)
    channel_count = torch.randint(1, 3, (count, 1), device=device)
    ranks = torch.rand(count, 8, device=device).argsort(dim=1).argsort(dim=1)
    dropped = ranks < channel_count
    X.masked_fill_(dropped[:, None, :, None], 0.)
    if metadata:
        return X, {"bands": bands, "lengths": lengths, "starts": starts, "dropped": dropped, "masked": masked}
    return X


def initialize_classifier(seed, encoder_state=None):
    """Identical randomly initialized heads in SSL and control, same seed."""
    from diagnose_training import seed_run
    seed_run(seed)
    model = FixedHeadWindowEEGNet()
    if encoder_state is not None:
        missing, unexpected = model.load_state_dict(encoder_state, strict=False)
        if set(missing) != {"classifier.weight", "classifier.bias"} or unexpected:
            raise ValueError("Pretraining state must contain all and only the two encoder blocks.")
    return model


def fine_optimizer(model):
    encoder = [*model.block1.parameters(), *model.block2.parameters()]
    return torch.optim.Adam([{"params": encoder, "lr": 1e-4},
                             {"params": model.classifier.parameters(), "lr": 1e-3}], weight_decay=0.)
