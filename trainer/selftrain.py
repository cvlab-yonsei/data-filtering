"""One round of self-training with web images.

teacher  = the fine-tuned model; pseudo labels = teacher softmax on every image of the unlabelled web pool
           (centre view), per class the K most confident images (K = pseudo_total / classes), soft labels;
student  = re-initialised from the same SSL encoder, trained on labelled + pseudo-labelled images for `epochs`
           epochs over the union (mixup, EMA), final (EMA) checkpoint.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

import data_loader.web as web
from data_loader.target import EvalStream, image, load_split, meta
from data_loader.transforms import normalise, square_crop_box
from models import classifier_from_backbone, classifier_from_state
from models.resnet import random_init
from trainer.finetune import evaluate
from utils.common import canonical_state_digest, derive_seed, fh, record

RATIO = (3 / 4, 4 / 3)


class Mixed(Dataset):
    """Positions < len(rows) are labelled target images, the rest pseudo-labelled web images (soft targets)."""

    def __init__(self, target, rows, labels, pnames, psoft, order, seed, n_classes, smoothing, scale, res=224):
        self.target, self.rows, self.labels, self.pnames, self.psoft = target, rows, labels, pnames, psoft
        self.order, self.seed, self.n, self.smoothing, self.scale, self.res = order, seed, n_classes, smoothing, scale, res

    def __len__(self):
        return int(self.order.size)

    def _rrc(self, array, rng):
        h, w = array.shape[:2]; area = h * w
        for _ in range(10):
            target = area * rng.uniform(*self.scale); r = math.exp(rng.uniform(math.log(RATIO[0]), math.log(RATIO[1])))
            cw, ch = int(round(math.sqrt(target * r))), int(round(math.sqrt(target / r)))
            if 0 < cw <= w and 0 < ch <= h:
                t, l = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1)); break
        else:
            s = min(h, w); t, l, cw, ch = (h - s) // 2, (w - s) // 2, s, s
        out = np.asarray(Image.fromarray(array).resize((self.res, self.res), Image.BICUBIC, box=(l, t, l + cw, t + ch)), dtype=np.uint8)
        return np.ascontiguousarray(out[:, ::-1] if rng.random() < 0.5 else out)

    def __getitem__(self, position):
        i = int(self.order[position]); rng = np.random.default_rng(derive_seed(self.seed, "selftrain_augment", position))
        if i < len(self.rows):
            a = image(self.target, self.rows[i]); t, l, e = square_crop_box(a.shape[0], rng, self.scale)
            v = np.asarray(Image.fromarray(a).resize((self.res, self.res), Image.BICUBIC, box=(l, t, l + e, t + e)), dtype=np.uint8)
            v = np.ascontiguousarray(v[:, ::-1] if rng.random() < 0.5 else v)
            y = np.full(self.n, self.smoothing / self.n, np.float32); y[int(self.labels[i])] += 1 - self.smoothing
            return torch.from_numpy(v), torch.from_numpy(y)
        j = i - len(self.rows)
        return torch.from_numpy(self._rrc(web.decode(self.pnames[j]), rng)), torch.from_numpy(self.psoft[j])


def train(target: str, rung: int, teacher_file: Path, encoder_file: Path, pool_names: list[str], out_file: Path,
          lr: float, ema: float, cfg: dict, ft_cfg: dict, workers: int = 5, use_cache: bool = True) -> dict:
    """cfg: recipe["selftrain"]; ft_cfg: recipe["finetune"]."""
    web.USE_CACHE = use_cache
    t0 = time.perf_counter(); dev = torch.device("cuda"); torch.backends.cudnn.benchmark = True
    n_classes = meta(target)["classes"]; k = round(cfg["pseudo_total"] / n_classes)
    teacher = classifier_from_state(torch.load(teacher_file, map_location="cpu")["model"], n_classes).to(dev)
    teacher = teacher.to(memory_format=torch.channels_last).eval()
    conf = np.zeros(len(pool_names), np.float32); pred = np.zeros(len(pool_names), np.int64)
    probs = np.zeros((len(pool_names), n_classes), np.float16)
    with torch.no_grad():
        for x, idx in DataLoader(web.CentreView(pool_names), batch_size=256, num_workers=workers):
            p = torch.softmax(teacher(normalise(x.to(dev))).float(), 1); c, kk = p.max(1)
            conf[idx.numpy()] = c.cpu().numpy(); pred[idx.numpy()] = kk.cpu().numpy(); probs[idx.numpy()] = p.cpu().numpy().astype(np.float16)
    keep = []
    for c in range(n_classes):
        ids = np.flatnonzero(pred == c); keep += ids[np.argsort(-conf[ids], kind="stable")][:k].tolist()
    keep = np.sort(np.array(keep)); pnames = [pool_names[i] for i in keep]; psoft = probs[keep].astype(np.float32)
    per_class = np.bincount(pred[keep], minlength=n_classes)

    rows, labels = load_split(target, rung); drows, dlabels = load_split(target, "development.json")
    n = len(rows) + len(pnames); batch = ft_cfg["batch"]
    g = torch.Generator().manual_seed(derive_seed(17, "selftrain_order"))
    order = np.concatenate([torch.randperm(n, generator=g).numpy() for _ in range(cfg["epochs"])])
    spe = n // batch; total = spe * cfg["epochs"]
    loader = DataLoader(Mixed(target, rows, labels, pnames, psoft, order[: total * batch], 17, n_classes,
                              ft_cfg["label_smoothing"], tuple(cfg["scale"]), ft_cfg["crop"]),
                        batch_size=batch, num_workers=workers, pin_memory=True, drop_last=True, persistent_workers=True, prefetch_factor=4)
    dloader = DataLoader(EvalStream(target, drows, dlabels, ft_cfg["crop"]), batch_size=256, num_workers=3)
    backbone = random_init() if str(encoder_file) == "random" else torch.load(encoder_file, map_location="cpu")["backbone"]
    model = classifier_from_backbone(backbone, n_classes, 17).to(dev).to(memory_format=torch.channels_last).train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=ft_cfg["momentum"], weight_decay=ft_cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda")
    ema_model = copy.deepcopy(model).eval() if ema else None
    mix_rng = np.random.default_rng(derive_seed(17, "selftrain_mixup")); step = 0; curve = []
    for x, y in loader:
        sc = 0.5 * (1 + math.cos(math.pi * step / total))
        for gr in opt.param_groups:
            gr["lr"] = lr * sc * gr.get("lr_scale", 1.0)
        x = normalise(x.to(dev, non_blocking=True)); y = y.to(dev, non_blocking=True)
        if cfg["mixup"]:
            lam = float(mix_rng.beta(cfg["mixup"], cfg["mixup"])); perm = torch.randperm(x.shape[0], device=dev)
            x = lam * x + (1 - lam) * x[perm]; y = lam * y + (1 - lam) * y[perm]
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        loss = -(y * torch.log_softmax(logits.float(), 1)).sum(1).mean()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); step += 1
        if ema_model is not None:
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema).add_(pm.detach(), alpha=1 - ema)
                for be, bm in zip(ema_model.buffers(), model.buffers()):
                    be.copy_(bm)
        if step % (spe * 5) == 0 or step == total:
            row = {"epoch": step // spe, "dev_top1": round(evaluate(model, dloader, dev), 6)}
            if ema_model is not None:
                row["ema_dev_top1"] = round(evaluate(ema_model, dloader, dev), 6)
            curve.append(row)
    final = curve[-1]["ema_dev_top1"] if ema_model is not None else curve[-1]["dev_top1"]
    if ema_model is not None:
        model = ema_model
    out_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {k_: v.cpu() for k_, v in model.state_dict().items()}}, out_file)
    info = {"artifact": "SELFTRAIN", "target": target, "rung": rung, "teacher": str(teacher_file), "teacher_sha256": fh(teacher_file),
            "encoder": str(encoder_file), "pool_images": len(pool_names), "k_per_class": k, "pseudo_images": len(pnames),
            "classes_with_pseudo": int((per_class > 0).sum()), "lr": lr, "ema": ema, "mixup": cfg["mixup"], "epochs": cfg["epochs"],
            "final_dev_top1": final, "curve": curve, "student_digest": canonical_state_digest(model.state_dict()),
            "checkpoint": str(out_file), "gpu_hours": round((time.perf_counter() - t0) / 3600, 4)}
    record(out_file.with_suffix(".json"), info)
    return info
