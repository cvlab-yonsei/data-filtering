"""MoCo-v3 self-supervised pretraining of ViT-S/16 on one web-image subset, single GPU.

Projection MLP (3 layers, 4096, 256, BN) and predictor (2 layers); momentum encoder with cosine momentum 0.99 -> 1;
symmetric in-batch InfoNCE (tau, scaled by 2 tau); AdamW (lr = blr x batch/256), linear warmup then cosine;
frozen random patch projection; random initialisation seeded by derive_seed(seed, "e0_vit_s16").
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

import data_loader.web as web
from data_loader.transforms import photometry
from models.vit import VIT_DIM, mlp, vit_s16
from utils.common import derive_seed, record


def contrastive(q, k, tau):
    q, k = F.normalize(q, dim=1), F.normalize(k, dim=1)
    return F.cross_entropy(q @ k.t() / tau, torch.arange(q.shape[0], device=q.device)) * 2 * tau


def train(names: list[str], out_file: Path, cfg: dict, seed: int = 17, workers: int = 6, use_cache: bool = True,
          smoke: int = 0) -> dict:
    web.USE_CACHE = use_cache
    t0 = time.perf_counter(); dev = torch.device("cuda"); torch.backends.cudnn.benchmark = True
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(derive_seed(seed, "e0_vit_s16"))
    base = vit_s16(); base.conv_proj.weight.requires_grad_(False); base.conv_proj.bias.requires_grad_(False)
    proj, pred = mlp([VIT_DIM, 4096, 4096, 256]), mlp([256, 4096, 256], last_bn=False)
    q_enc = torch.nn.Sequential(base, proj).to(dev); predictor = pred.to(dev)
    k_enc = copy.deepcopy(q_enc)
    for p in k_enc.parameters():
        p.requires_grad_(False)
    params = [p for p in list(q_enc.parameters()) + list(predictor.parameters()) if p.requires_grad]
    batch = cfg["batch"]; lr = cfg["blr"] * batch / 256
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=cfg["weight_decay"], betas=(0.9, 0.95)); scaler = torch.amp.GradScaler("cuda")
    draws = smoke * batch if smoke else cfg["draws"]; total = draws // batch; warm = max(1, int(cfg["warmup_frac"] * total))
    m0 = cfg["momentum_start"]
    loader = DataLoader(web.DrawStream(names, seed, total * batch, 0, cfg["crop"]), batch_size=batch, shuffle=False,
                        num_workers=workers, pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=6)
    losses = np.zeros(total, np.float32); step = 0; progress = out_file.with_suffix(".progress.json")
    for first, second, prm in loader:
        if step >= total:
            break
        sc = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))
        for g in opt.param_groups:
            g["lr"] = lr * sc
        m = 1 - 0.5 * (1 - m0) * (1 + math.cos(math.pi * step / total))
        prm = prm.to(dev, non_blocking=True)
        x1 = photometry(first.to(dev, non_blocking=True), prm[:, 0]).contiguous()
        x2 = photometry(second.to(dev, non_blocking=True), prm[:, 1]).contiguous()
        with torch.autocast("cuda", dtype=torch.float16):
            q1, q2 = predictor(q_enc(x1)), predictor(q_enc(x2))
            with torch.no_grad():
                k1, k2 = k_enc(x1), k_enc(x2)
            loss = contrastive(q1.float(), k2.float(), cfg["tau"]) + contrastive(q2.float(), k1.float(), cfg["tau"])
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        with torch.no_grad():
            for pq, pk in zip(q_enc.parameters(), k_enc.parameters()):
                pk.mul_(m).add_(pq.detach(), alpha=1 - m)
            for bq, bk in zip(q_enc.buffers(), k_enc.buffers()):
                bk.copy_(bq)
        losses[step] = float(loss.detach()); step += 1
        if step % 2000 == 0 or step == total:
            progress.write_text(json.dumps({"step": step, "total_steps": total, "loss_last500": float(losses[max(0, step - 500):step].mean()),
                                            "draws_per_second": round(step * batch / (time.perf_counter() - t0), 1)}))
    backbone = base.state_dict()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": backbone, "seed": seed, "draws": draws, "arch": "vit_s16"}, out_file)
    info = {"artifact": "SSL_MOCOV3", "arch": "vit_s16", "images": len(names), "draws": draws, "steps": total, "batch": batch,
            "lr": lr,
            "losses_finite": bool(np.isfinite(losses).all()), "loss_first_last": [float(losses[0]), float(losses[-1])],
            "checkpoint": str(out_file), "gpu_hours": round((time.perf_counter() - t0) / 3600, 4)}
    record(out_file.with_suffix(".json"), info)
    return info
