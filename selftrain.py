"""One round of self-training on top of a fine-tuned model.

Pseudo-label a pool of web images with the fine-tuned teacher, then retrain from the same SSL encoder on the labelled
and pseudo-labelled images. Pools: a filter arm uses its own 141,726-image selection
(data/<dataset>/selection/<filter>_141726.json); the other arms use data/web/random_141726.json.
With --encoder random (scratch baseline): learning rate of the scratch recipe and no EMA.

usage: python selftrain.py --target food101 --teacher work/food101_RCB.pt --encoder weights/food101_RCB.pt \
          --pool data/food101/selection/RCB_141726.json --out work/food101_RCB_st.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

from data_loader.web import load_list
from trainer.selftrain import train
from utils.common import RECIPE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True); ap.add_argument("--teacher", required=True)
    ap.add_argument("--encoder", required=True, help="SSL encoder checkpoint, or 'random' for the scratch baseline")
    ap.add_argument("--pool", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--labels", type=int, default=40, help="labelled images per class (as for the teacher)")
    ap.add_argument("--workers", type=int, default=5); ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    scratch = a.encoder == "random"
    lr = RECIPE["finetune"]["resnet_scratch" if scratch else "resnet"]["lr"]
    ema = 0.0 if scratch else RECIPE["selftrain"]["ema"]
    train(a.target, a.labels, Path(a.teacher), Path(a.encoder), load_list(a.pool), Path(a.out), lr, ema,
          RECIPE["selftrain"], RECIPE["finetune"], a.workers, not a.no_cache)


if __name__ == "__main__":
    main()
