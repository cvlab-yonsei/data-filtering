"""ResNet encoders and classifiers (torchvision definitions, no pretrained weights)."""
from __future__ import annotations

import torch
from torch import nn
from torchvision.models import resnet18, resnet34, resnet50

from utils.common import derive_seed

ARCHS = {"resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50}
SPLIT_BN = 8   # MoCo's shuffling-BN stand-in on one GPU: BN statistics over 8 chunks of the batch (32 images each)


class SplitBatchNorm(nn.BatchNorm2d):
    """Normalise within SPLIT_BN disjoint chunks of the batch (training only)."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if not self.training or value.shape[0] % SPLIT_BN:
            return super().forward(value)
        chunks = value.view(SPLIT_BN, -1, *value.shape[1:])
        return torch.stack([super(SplitBatchNorm, self).forward(c) for c in chunks]).view_as(value)


def _convert_bn(module: nn.Module) -> nn.Module:
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            replacement = SplitBatchNorm(child.num_features, eps=child.eps, momentum=child.momentum)
            replacement.load_state_dict(child.state_dict())
            setattr(module, name, replacement)
        else:
            _convert_bn(child)
    return module


def build_moco_encoder(e0_backbone: dict, arch: str, hidden: int, dim: int) -> nn.Module:
    """Backbone from the E0 initialisation + MoCo-v2 projection MLP in `fc`, with split BN."""
    model = ARCHS[arch](weights=None)
    missing, unexpected = model.load_state_dict(e0_backbone, strict=False)
    if unexpected or any(not n.startswith("fc.") for n in missing):
        raise SystemExit(f"E0 does not fit: missing={missing} unexpected={unexpected}")
    model.fc = nn.Sequential(nn.Linear(model.fc.in_features, hidden), nn.ReLU(inplace=True), nn.Linear(hidden, dim))
    return _convert_bn(model)


def arch_of(state: dict) -> str:
    """ResNet depth from a state dict: bottleneck -> 50, three layer1 blocks -> 34, else 18."""
    return "resnet50" if "layer1.0.conv3.weight" in state else "resnet34" if "layer1.2.conv1.weight" in state else "resnet18"


def feature_encoder(backbone: dict) -> nn.Module:
    """Backbone with an identity head (pooled features), e.g. the relevance encoder."""
    m = ARCHS[arch_of(backbone)](weights=None); m.fc = nn.Identity()
    missing, unexpected = m.load_state_dict(backbone, strict=False)
    assert not unexpected and all(k.startswith("fc.") for k in missing)
    return m


def random_init(arch: str = "resnet18", seed: int = 17) -> dict:
    """The random initialisation (E0) every run starts from: seeded torchvision weights, without the head.
    The seed tag is "init" for ResNet-18 and "e0_<arch>" otherwise (as in the original runs)."""
    torch.manual_seed(derive_seed(seed, "init" if arch == "resnet18" else f"e0_{arch}"))
    return {k: v for k, v in ARCHS[arch](weights=None).state_dict().items() if not k.startswith("fc.")}
