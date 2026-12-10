"""PyTorch residual MLP for flow classification + focal loss."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock(nn.Module):
    """Pre-norm residual block:  x + Dropout(W2 * GELU(W1 * LayerNorm(x))).

    Why residual: the identity path lets gradients flow unchanged, so stacking blocks can
    never be worse than a shallower net (a block can learn ~0); combined with LayerNorm it
    keeps activations well-scaled on heavy-tailed flow statistics. LayerNorm (not BatchNorm)
    is used inside the blocks because it normalises per sample: behaviour at inference does
    not depend on batch composition or on running statistics estimated on the train regime,
    which matters when the traffic distribution shifts (Friday stress test)."""

    def __init__(self, dim: int, expansion: int = 2, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * expansion)
        self.fc2 = nn.Linear(dim * expansion, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.norm(x)))))


class ResidualMLP(nn.Module):
    """stem (BatchNorm1d on raw inputs -> Linear -> GELU) -> N residual blocks ->
    bottleneck head (LayerNorm -> Linear -> GELU -> Dropout -> Linear) -> 1 logit."""

    def __init__(self, in_dim: int, width: int = 128, n_blocks: int = 2, expansion: int = 2,
                 bottleneck: int = 32, dropout: float = 0.2):
        super().__init__()
        self.stem = nn.Sequential(nn.BatchNorm1d(in_dim), nn.Linear(in_dim, width), nn.GELU())
        self.blocks = nn.Sequential(*[ResidualBlock(width, expansion, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, bottleneck), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(bottleneck, 1))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x))).squeeze(-1)


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class FocalLoss(nn.Module):
    """Binary focal loss (Lin et al., 2017): FL = -alpha_t (1-p_t)^gamma log(p_t).
    Down-weights easy, well-classified flows (the bulk of BENIGN) so the gradient focuses on
    hard / rare examples; alpha re-weights the positive (attack) class."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * target + (1 - p) * (1 - target)
        alpha_t = self.alpha * target + (1 - self.alpha) * (1 - target)
        return (alpha_t * (1 - p_t) ** self.gamma * bce).mean()


def make_loss(kind: str, pos_weight: float) -> nn.Module:
    if kind == "wbce":
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, dtype=torch.float32))
    if kind == "focal":
        return FocalLoss(alpha=0.75, gamma=2.0)
    raise ValueError(kind)
