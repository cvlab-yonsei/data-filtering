"""Score one shard of the web pool for one or more user datasets.

For every web image: quality statistics, each dataset's scorer prediction (class and confidence) and, with
--features, relevance-encoder features (needed once, for RCB). The scorer of a dataset is a classifier trained on that
dataset's labelled images (weights/scorer/resnet18/<dataset>.pt).
Results go to work/scores/shardKKofNN.npz; build_filter.py merges the shards.

usage: for k in 0 .. 7: CUDA_VISIBLE_DEVICES=k python score_pool.py --shard k --shards 8 --features food101 pets &
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from data_loader.target import meta
from data_loader.web import pool_names
from filtering.score import score_shard
from models import classifier_from_state
from models.resnet import feature_encoder
from utils.common import PATHS


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("targets", nargs="+")
    ap.add_argument("--shard", type=int, default=0); ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--features", action="store_true", help="also extract relevance-encoder features (for RCB)")
    ap.add_argument("--workers", type=int, default=8); a = ap.parse_args(); t0 = time.perf_counter()
    W = Path(PATHS["weights_dir"]); out = Path(PATHS["work_dir"]) / "scores"; out.mkdir(parents=True, exist_ok=True)
    scorers = {t: classifier_from_state(torch.load(W / f"scorer/resnet18/{t}.pt", map_location="cpu")["model"],
                                        meta(t)["classes"]).cuda().eval() for t in a.targets}
    enc = feature_encoder(torch.load(W / "relevance_encoder_resnet18.pt", map_location="cpu")["backbone"]).cuda().eval() \
        if a.features else None
    names = pool_names(); lo, hi = a.shard * len(names) // a.shards, (a.shard + 1) * len(names) // a.shards
    res = score_shard(names[lo:hi], scorers, enc, a.workers)
    np.savez(out / f"shard{a.shard:02d}of{a.shards:02d}.npz", lo=lo, hi=hi, **res)
    print("shard", a.shard, hi - lo, f"{time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
