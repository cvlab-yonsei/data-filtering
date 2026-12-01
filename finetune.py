"""Fine-tune on a user dataset's labelled images.

--init random  : the scratch baseline, starting from the seeded random initialisation (E0);
--init <file>  : an SSL encoder checkpoint ({"backbone": state_dict}).
Hyper-parameters come from configs/recipe.json ("resnet_scratch" for --init random, "resnet" otherwise);
epochs = clip(6840 x 64 / n_labelled, 30, 200).

usage: python finetune.py --target food101 --init random --out work/finetune/resnet18/food101/L1_40/scratch.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from data_loader.target import epochs_for, load_split
from models.resnet import random_init
from trainer.finetune import train
from utils.common import RECIPE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True); ap.add_argument("--init", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="resnet18", choices=("resnet18", "resnet34", "resnet50"))
    ap.add_argument("--rung", type=int, default=40, help="labels per class (10 / 20 / 40 / 80 / 160 / 320 / 640)")
    ap.add_argument("--seed", type=int, default=RECIPE["seed"]); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=0, help="override the horizon (debugging only)")
    a = ap.parse_args()
    scratch = a.init == "random"
    backbone = random_init(a.arch, a.seed) if scratch else torch.load(a.init, map_location="cpu")["backbone"]
    hp = dict(RECIPE["finetune"]["resnet_scratch" if scratch else "resnet"])
    rows, _ = load_split(a.target, a.rung)
    train(a.target, a.rung, backbone, a.init, Path(a.out), hp, RECIPE["finetune"],
          a.epochs or epochs_for(len(rows), RECIPE), a.seed, a.workers)


if __name__ == "__main__":
    main()
