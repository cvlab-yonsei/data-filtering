"""Classifier construction shared by fine-tuning, self-training, scoring and evaluation."""
from __future__ import annotations

import torch
from torch import nn

from models.resnet import ARCHS, arch_of
from utils.common import derive_seed


def classifier_from_backbone(backbone: dict, n_classes: int, seed: int = 17, arch: str | None = None) -> nn.Module:
    """SSL backbone (or E0) + a freshly initialised linear head (seeded as in the original runs)."""
    torch.manual_seed(derive_seed(seed, "finetune_init"))
    m = ARCHS[arch or arch_of(backbone)](weights=None)
    missing, unexpected = m.load_state_dict(backbone, strict=False)
    if unexpected or any(not n.startswith("fc.") for n in missing):
        raise SystemExit(f"BACKBONE_MISMATCH missing={missing} unexpected={unexpected}")
    torch.manual_seed(derive_seed(seed, "finetune_head")); m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def classifier_from_state(state: dict, n_classes: int) -> nn.Module:
    """A trained classifier (fine-tuned or self-trained checkpoint['model'])."""
    m = ARCHS[arch_of(state)](weights=None); m.fc = nn.Linear(m.fc.in_features, n_classes)
    m.load_state_dict(state)
    return m
