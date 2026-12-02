"""ViT-S/16 (torchvision, no pretrained weights), MoCo-v3 heads, and the layer-decay optimiser."""
from __future__ import annotations

import math

import torch
from torch import nn
from torchvision.models.vision_transformer import VisionTransformer

VIT_DIM = 384
VIT_DEPTH = 12


class ViTAnyRes(VisionTransformer):
    """torchvision ViT whose position embedding is bicubically resized for inputs other than 224 (evaluation views)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        x = self.conv_proj(x)
        gh, gw = x.shape[-2:]
        x = x.reshape(n, self.hidden_dim, -1).permute(0, 2, 1)
        x = torch.cat([self.class_token.expand(n, -1, -1), x], dim=1)
        pos = self.encoder.pos_embedding
        if pos.shape[1] != x.shape[1]:
            g0 = int(round((pos.shape[1] - 1) ** 0.5))
            grid = pos[:, 1:].reshape(1, g0, g0, -1).permute(0, 3, 1, 2)
            grid = nn.functional.interpolate(grid.float(), size=(gh, gw), mode="bicubic", align_corners=False).to(pos.dtype)
            pos = torch.cat([pos[:, :1], grid.permute(0, 2, 3, 1).reshape(1, gh * gw, -1)], dim=1)
        x = self.encoder.ln(self.encoder.layers(self.encoder.dropout(x + pos)))
        return self.heads(x[:, 0])


def vit_s16() -> nn.Module:
    m = ViTAnyRes(image_size=224, patch_size=16, num_layers=VIT_DEPTH, num_heads=6, hidden_dim=VIT_DIM, mlp_dim=1536)
    m.heads = nn.Identity()
    return m


def is_vit_state(state: dict) -> bool:
    return "conv_proj.weight" in state


def mlp(dims, last_bn=True):
    """MoCo-v3 projection / prediction MLP."""
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1], bias=False))
        if i < len(dims) - 2:
            layers += [nn.BatchNorm1d(dims[i + 1]), nn.ReLU(inplace=True)]
        elif last_bn:
            layers.append(nn.BatchNorm1d(dims[i + 1], affine=False))
    return nn.Sequential(*layers)


def _layer_id(name: str) -> int:
    if name.startswith(("conv_proj", "class_token", "encoder.pos_embedding")):
        return 0
    if name.startswith("encoder.layers.encoder_layer_"):
        return int(name.split(".")[2].rsplit("_", 1)[1]) + 1
    return VIT_DEPTH + 1                                      # encoder.ln, heads


def vit_param_groups(model: nn.Module, weight_decay: float, layer_decay: float) -> list[dict]:
    groups: dict = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lid = _layer_id(name); no_wd = p.ndim == 1 or name in ("class_token", "encoder.pos_embedding")
        key = (lid, no_wd)
        if key not in groups:
            groups[key] = {"params": [], "weight_decay": 0.0 if no_wd else weight_decay,
                           "lr_scale": layer_decay ** (VIT_DEPTH + 1 - lid)}
        groups[key]["params"].append(p)
    return list(groups.values())


def vit_optimizer(model: nn.Module, lr: float, weight_decay: float = 0.05, layer_decay: float = 0.75):
    return torch.optim.AdamW(vit_param_groups(model, weight_decay, layer_decay), lr=lr, betas=(0.9, 0.999))


def warmup_cosine(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))
