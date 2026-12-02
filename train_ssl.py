"""Self-supervised pretraining on a list of web images, starting from the seeded random initialisation.

ResNet: MoCo-v2 with multi-crop (2 x 224 + 4 x 96 views), configs/recipe.json "ssl_mocov2".
ViT-S/16: MoCo-v3 (2 x 224 views), "ssl_mocov3".

usage: python train_ssl.py --images data/web/pool.json --out weights/ssl/resnet18/all_web.pt
       python train_ssl.py --images data/web/random_73937.json --local-crops 0 --out weights/relevance_encoder_resnet18.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data_loader.web import load_list
from models import random_init
from trainer import ssl_mocov2, ssl_mocov3
from utils.common import RECIPE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="image list json (paths relative to web_root)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="resnet18", choices=("resnet18", "resnet34", "resnet50", "vit_s16"))
    ap.add_argument("--draws", type=int, default=0, help="override the number of draws (default: recipe)")
    ap.add_argument("--local-crops", type=int, default=-1, help="override the number of 96 px local views (ResNet; 0: two views only)")
    ap.add_argument("--seed", type=int, default=RECIPE["seed"]); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-cache", action="store_true", help="always decode image files (the pixel cache is only a speed-up)")
    a = ap.parse_args()
    vit = a.arch == "vit_s16"
    cfg = dict(RECIPE["ssl_mocov3" if vit else "ssl_mocov2"], **({"draws": a.draws} if a.draws else {}))
    if vit:
        ssl_mocov3.train(load_list(a.images), Path(a.out), cfg, a.seed, a.workers, not a.no_cache)
        return
    if a.local_crops >= 0:
        cfg["local_crops"] = a.local_crops
    ssl_mocov2.train(load_list(a.images), a.arch, random_init(a.arch, a.seed), Path(a.out), cfg, a.seed, a.workers, not a.no_cache)


if __name__ == "__main__":
    main()
