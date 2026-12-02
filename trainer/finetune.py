"""Supervised fine-tuning on the user's labelled images: fixed horizon, final checkpoint kept.

ResNet: SGD with a cosine schedule. ViT: AdamW with layer-wise lr decay, warmup then cosine. Mixed precision, label smoothing.
The development split is evaluated about `eval_points` times (it is used only to choose between the fine-tuned
and the self-trained model afterwards, never to stop training).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data_loader.target import EvalStream, TrainStream, load_split, meta
from data_loader.transforms import normalise
from models import classifier_from_backbone
from models.vit import vit_optimizer, warmup_cosine
from utils.common import derive_seed, record


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device) -> float:
    model.eval(); correct = seen = 0
    for raw, target in loader:
        logits = model(normalise(raw.to(device, non_blocking=True)))
        correct += int((logits.argmax(1).cpu() == target).sum()); seen += int(target.numel())
    model.train()
    return correct / seen


def train(target: str, labels_per_class: int, backbone: dict, init_name: str, out_file: Path, hp: dict, cfg: dict, epochs: int,
          seed: int = 17, workers: int = 4) -> dict:
    """backbone: SSL encoder or random initialisation; hp: lr, scale_min (+ layer_decay, weight_decay, warmup_epochs for ViT);
    cfg: recipe["finetune"]."""
    started = time.perf_counter(); torch.backends.cudnn.benchmark = True; device = torch.device("cuda")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    model = classifier_from_backbone(backbone, meta(target)["classes"], seed).to(device).to(memory_format=torch.channels_last).train()
    rows, labels = load_split(target, labels_per_class); dev_rows, dev_labels = load_split(target, "development.json")
    batch = cfg["batch"]; eval_every = max(1, epochs // cfg["eval_points"])
    gen = torch.Generator().manual_seed(derive_seed(seed, "finetune_order"))
    order = np.concatenate([torch.randperm(len(rows), generator=gen).numpy() for _ in range(epochs)])
    spe = len(rows) // batch; total = spe * epochs
    loader = DataLoader(TrainStream(target, rows, labels, order[: total * batch], seed, (hp["scale_min"], cfg["scale_max"]), cfg["crop"]),
                        batch_size=batch, shuffle=False, num_workers=workers, pin_memory=True, drop_last=True,
                        persistent_workers=workers > 0, prefetch_factor=4)
    dev_loader = DataLoader(EvalStream(target, dev_rows, dev_labels, cfg["crop"]), batch_size=256, shuffle=False,
                            num_workers=max(1, workers // 2), pin_memory=True)
    vit = "layer_decay" in hp
    if vit:
        opt = vit_optimizer(model, hp["lr"], hp["weight_decay"], hp["layer_decay"]); warm = hp["warmup_epochs"] * spe
    else:
        opt = torch.optim.SGD(model.parameters(), lr=hp["lr"], momentum=cfg["momentum"], weight_decay=cfg["weight_decay"])
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"]); scaler = torch.amp.GradScaler("cuda")
    curve, losses, step, epoch = [], np.zeros(total, np.float32), 0, 0
    for raw, y in loader:
        scale = warmup_cosine(step, total, warm) if vit else 0.5 * (1.0 + math.cos(math.pi * step / max(total, 1)))
        for g in opt.param_groups:
            g["lr"] = hp["lr"] * scale * g.get("lr_scale", 1.0)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = criterion(model(normalise(raw.to(device, non_blocking=True))), y.to(device, non_blocking=True))
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        losses[step] = float(loss.detach()); step += 1
        if step % spe:
            continue
        epoch += 1
        if epoch % eval_every and epoch != epochs:
            continue
        curve.append({"epoch": epoch, "dev_top1": round(evaluate(model, dev_loader, device), 6),
                      "train_loss": round(float(losses[step - spe:step].mean()), 6)})
        out_file.with_suffix(".progress.json").write_text(json.dumps(curve[-1]))
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "labels_per_class": labels_per_class, "seed": seed}, out_file)
    info = {"artifact": "FINETUNE", "target": target, "labels_per_class": labels_per_class, "train_images": len(rows), "epochs": epochs, "hp": hp,
            "final_dev_top1": curve[-1]["dev_top1"], "development_curve": curve, "init": init_name,
            "checkpoint": str(out_file),
            "losses_finite": bool(np.isfinite(losses[:step]).all()), "gpu_hours": round((time.perf_counter() - started) / 3600, 5)}
    record(out_file.with_suffix(".json"), info)
    return info
