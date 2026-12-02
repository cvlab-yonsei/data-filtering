"""Model construction shared by pretraining, fine-tuning, self-training, scoring and evaluation (ResNet and ViT-S/16)."""
from __future__ import annotations

import torch
from torch import nn

from models.resnet import ARCHS, resnet_arch
from models.vit import VIT_DIM, is_vit_state, vit_s16
from utils.common import derive_seed


def arch_of(state: dict) -> str:
    return "vit_s16" if is_vit_state(state) else resnet_arch(state)


def _network(arch: str) -> nn.Module:
    return vit_s16() if arch == "vit_s16" else ARCHS[arch](weights=None)


def random_init(arch: str = "resnet18", seed: int = 17) -> dict:
    """The random initialisation (E0) every run starts from: seeded torchvision weights, without the head.
    The seed tag is "init" for ResNet-18 and "e0_<arch>" otherwise (as in the original runs)."""
    torch.manual_seed(derive_seed(seed, "init" if arch == "resnet18" else f"e0_{arch}"))
    return {k: v for k, v in _network(arch).state_dict().items() if not k.startswith("fc.")}


def _with_head(m: nn.Module, n_classes: int) -> nn.Module:
    if hasattr(m, "conv_proj"):                               # ViT
        m.heads = nn.Linear(VIT_DIM, n_classes)
    else:
        m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def classifier_from_backbone(backbone: dict, n_classes: int, seed: int = 17) -> nn.Module:
    """SSL backbone (or E0) + a freshly initialised linear head (seeded as in the original runs)."""
    torch.manual_seed(derive_seed(seed, "finetune_init"))
    m = _network(arch_of(backbone))
    missing, unexpected = m.load_state_dict(backbone, strict=False)
    if unexpected or any(not n.startswith("fc.") for n in missing):
        raise SystemExit(f"BACKBONE_MISMATCH missing={missing} unexpected={unexpected}")
    torch.manual_seed(derive_seed(seed, "finetune_head"))
    return _with_head(m, n_classes)


def classifier_from_state(state: dict, n_classes: int) -> nn.Module:
    """A trained classifier (fine-tuned or self-trained checkpoint['model'])."""
    m = _with_head(_network(arch_of(state)), n_classes)
    m.load_state_dict(state)
    return m
