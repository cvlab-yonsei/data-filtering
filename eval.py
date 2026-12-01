"""Evaluate trained classifiers on a user dataset's test split.

Views: centre 224, full 256 + horizontal flip, and multiscale (full 256 + flip, centre 224 + flip, 288 + flip; softmax
averaged). The reported number is multiscale top-1 (%).

With --pick, the model reported is the one with the higher development accuracy (final_dev_top1 in the .json record
next to each checkpoint; ties go to the first), e.g. the fine-tuned vs the self-trained model.

usage: python eval.py --target food101 --out results/food101_RCB.json --pick finetune=work/food101_RCB.pt selftrain=work/food101_RCB_st.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as Fn

from data_loader.target import image, load_split, meta
from data_loader.transforms import normalise
from models import classifier_from_state
from utils.common import record


@torch.no_grad()
def evaluate(target: str, ckpt: str) -> dict:
    rows, labels = load_split(target, "test.json")
    m = classifier_from_state(torch.load(ckpt, map_location="cpu")["model"], meta(target)["classes"]).cuda()
    m = m.to(memory_format=torch.channels_last).eval()
    sm = lambda z: torch.softmax(m(z).float(), 1); hit = {"centre224": 0, "full256_flip": 0, "multiscale": 0}
    for i in range(0, len(rows), 128):
        x = normalise(torch.from_numpy(np.stack([image(target, r) for r in rows[i:i + 128]])).cuda())
        y = torch.as_tensor(labels[i:i + 128]).cuda()
        c = x[:, :, 16:240, 16:240]; up = Fn.interpolate(x, size=288, mode="bilinear", align_corners=False); f = sm(x) + sm(x.flip(3))
        for k, p in (("centre224", m(c)), ("full256_flip", f), ("multiscale", f + sm(c) + sm(c.flip(3)) + sm(up) + sm(up.flip(3)))):
            hit[k] += int((p.argmax(1) == y).sum())
    return {k: round(100 * v / len(rows), 2) for k, v in hit.items()} | {"checkpoint": ckpt}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--target", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pick", action="store_true", help="report the checkpoint with the higher development accuracy")
    ap.add_argument("ckpts", nargs="+", help="name=checkpoint.pt"); a = ap.parse_args()
    out = {}
    for arg in a.ckpts:
        name, ck = arg.split("=", 1); out[name] = evaluate(a.target, ck)
        rec = Path(ck).with_suffix(".json")
        if rec.exists():
            out[name]["final_dev_top1"] = json.loads(rec.read_text())["final_dev_top1"]
        print(name, out[name]["multiscale"], flush=True)
    payload = {"target": a.target, "results": out}
    if a.pick:
        best = max(out, key=lambda k: out[k].get("final_dev_top1", -1))
        payload["selected"] = {"name": best, "multiscale": out[best]["multiscale"]}
    record(Path(a.out), payload)


if __name__ == "__main__":
    main()
