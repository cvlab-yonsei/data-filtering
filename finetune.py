"""Fine-tune on a user dataset's labelled images.

--init random  : the scratch baseline, starting from the seeded random initialisation (E0);
--init <file>  : an SSL encoder checkpoint ({"backbone": state_dict}).
Hyper-parameters come from configs/recipe.json by architecture: "resnet" / "vit", or "resnet_scratch" / "vit_scratch"
for --init random;
epochs = clip(6840 x 64 / n_labelled, 30, 200).

usage: python finetune.py --target food101 --init random --out work/food101_scratch.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data_loader.target import epochs_for, load_split
from models import arch_of, random_init
from trainer.finetune import train
from utils.common import RECIPE


def hyperparameters(arch: str, scratch: bool) -> dict:
    return dict(RECIPE["finetune"][("vit" if arch == "vit_s16" else "resnet") + ("_scratch" if scratch else "")])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True); ap.add_argument("--init", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="resnet18", choices=("resnet18", "resnet34", "resnet50", "vit_s16"),
                    help="architecture of --init random (otherwise read from the checkpoint)")
    ap.add_argument("--labels", type=int, default=40, help="labelled images per class (10 / 20 / 40 / 80 / 160 / 320 / 640)")
    ap.add_argument("--seed", type=int, default=RECIPE["seed"]); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=0, help="override the horizon (debugging only)")
    a = ap.parse_args()
    scratch = a.init == "random"
    backbone = random_init(a.arch, a.seed) if scratch else torch.load(a.init, map_location="cpu")["backbone"]
    hp = hyperparameters(arch_of(backbone), scratch)
    rows, _ = load_split(a.target, a.labels)
    train(a.target, a.labels, backbone, a.init, Path(a.out), hp, RECIPE["finetune"],
          a.epochs or epochs_for(len(rows), RECIPE), a.seed, a.workers)


if __name__ == "__main__":
    main()
