"""MoCo-v2 (multi-crop) self-supervised pretraining of a ResNet on a list of web images, single GPU."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import data_loader.web as web
import models.resnet as resnet
from data_loader.transforms import photometry
from utils.common import canonical_state_digest, derive_seed, fh, record


def train(names: list[str], arch: str, e0: dict, out_file: Path, cfg: dict, seed: int = 17,
          workers: int = 6, use_cache: bool = True, smoke: int = 0) -> dict:
    web.USE_CACHE = use_cache
    resnet.SPLIT_BN = cfg["split_bn"]
    started = time.perf_counter(); torch.backends.cudnn.benchmark = True; device = torch.device("cuda")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    query = resnet.build_moco_encoder(e0, arch, cfg["moco_hidden"], cfg["moco_dim"]).to(device)
    query = query.to(memory_format=torch.channels_last)
    key = copy.deepcopy(query)
    for p in key.parameters():
        p.requires_grad_(False)
    init_digest = canonical_state_digest(query.state_dict())
    opt = torch.optim.SGD(query.parameters(), lr=cfg["lr"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    queue = F.normalize(torch.randn(cfg["moco_dim"], cfg["moco_queue"],
                                    generator=torch.Generator(device="cpu").manual_seed(derive_seed(seed, "queue"))).to(device), dim=0)

    batch = cfg["batch"]; draws = smoke * batch if smoke else cfg["draws"]; total = draws // batch
    nl, tau, warm = cfg["local_crops"], cfg["temperature"], cfg["warmup_steps"]
    loader = DataLoader(web.DrawStream(names, seed, total * batch, nl, cfg["crop"], cfg["local_size"]), batch_size=batch,
                        shuffle=False, num_workers=workers, pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=6)
    losses = np.zeros(total, np.float32); step = 0
    progress = out_file.with_suffix(".progress.json")
    for b in loader:
        if step >= total:
            break
        first, second, prm = b[:3]
        scale = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(total - warm, 1)))
        for g in opt.param_groups:
            g["lr"] = cfg["lr"] * scale
        prm = prm.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            q = F.normalize(query(photometry(first.to(device, non_blocking=True), prm[:, 0])), dim=1)
            with torch.no_grad():
                k = F.normalize(key(photometry(second.to(device, non_blocking=True), prm[:, 1])), dim=1)
            logits = torch.cat([(q * k).sum(1, keepdim=True), q @ queue], 1) / tau
            loss = F.cross_entropy(logits, torch.zeros(logits.shape[0], dtype=torch.long, device=device))
            if nl:
                lv, lp = b[3].to(device, non_blocking=True), b[4].to(device, non_blocking=True)
                ql = F.normalize(query(photometry(lv.flatten(0, 1), lp.flatten(0, 1))), dim=1).view(-1, nl, q.shape[1])
                local = 0.0
                for j in range(nl):
                    lj = torch.cat([(ql[:, j] * k).sum(1, keepdim=True), ql[:, j] @ queue], 1) / tau
                    local = local + F.cross_entropy(lj, torch.zeros(lj.shape[0], dtype=torch.long, device=device))
                loss = (loss + local) / (1 + nl)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        with torch.no_grad():
            for online, target in zip(query.parameters(), key.parameters()):
                target.mul_(cfg["moco_ema"]).add_(online.detach(), alpha=1 - cfg["moco_ema"])
            queue = torch.cat([k.t().float(), queue], 1)[:, :cfg["moco_queue"]]
        losses[step] = float(loss.detach()); step += 1
        if step % 2000 == 0 or step == total:
            progress.write_text(json.dumps({"step": step, "total_steps": total, "loss_last500": float(losses[max(0, step - 500):step].mean()),
                                            "draws_per_second": round(step * batch / (time.perf_counter() - started), 1)}))

    backbone = {k_: v for k_, v in query.state_dict().items() if not k_.startswith("fc.")}
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"backbone": backbone, "seed": seed, "draws": draws}, out_file)
    info = {"artifact": "SSL_MOCOV2", "arch": arch, "images": len(names), "draws": draws, "steps": total, "batch": batch,
            "local_crops": nl, "init_state_digest": init_digest,
            "final_backbone_digest": canonical_state_digest(backbone), "losses_finite": bool(np.isfinite(losses).all()),
            "loss_first_last": [float(losses[0]), float(losses[-1])],
            "loss_array_sha256": hashlib.sha256(losses.tobytes()).hexdigest(), "checkpoint": str(out_file),
            "checkpoint_sha256": fh(out_file), "gpu_hours": round((time.perf_counter() - started) / 3600, 4)}
    record(out_file.with_suffix(".json"), info)
    return info
