"""Select web images for one user dataset with every filter: class-balanced (CBF), relevance-first class-balanced
(RCB), class- and exemplar-balanced (CEB) and relevance-first class- and exemplar-balanced (RCEB).

Reads the scored pool (score_pool.py), the dataset's labelled images (quality thresholds, relevance, exemplar
assignment) and the relevance encoder, and writes data/<dataset>/selection/{CBF,RCB,CEB,RCEB}_<n>.json for the SSL
subset (73,937 images) and the self-training pool (141,726 images), plus selection.json (per-class counts, relevance,
and the filter chosen for the dataset by the training-free rule). RCB, CEB, RCEB and the choice need the relevance
features (score_pool.py --features); without them only CBF is built and CBF is used.

usage: python build_filter.py food101
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import torch

from data_loader.target import DATA_DIR, image, load_split, meta
from data_loader.transforms import normalise
from data_loader.web import pool_names, quality_stats
from filtering.filters import (choose_filter, class_balanced, class_exemplar_balanced, exemplar_owner, quality_mask,
                               relevance, relevance_exemplar_balanced, relevance_first, selection_statistics)
from models.resnet import feature_encoder
from utils.common import PATHS, RECIPE, write_json


def load_scores(target: str):
    shards = sorted(glob.glob(str(Path(PATHS["work_dir"]) / "scores/shard*.npz")))
    if not shards:
        raise SystemExit("run score_pool.py first")
    parts = [np.load(s) for s in shards]
    stats = np.concatenate([p["stats"] for p in parts])
    arg = np.concatenate([p[f"{target}__argmax"] for p in parts]).astype(np.int64)
    conf = np.concatenate([p[f"{target}__conf"] for p in parts]).astype(np.float32)
    feat_file = Path(PATHS["work_dir"]) / "scores/pool_features.npy"
    if not feat_file.exists():
        if "features" not in parts[0]:
            return stats, arg, conf, None
        np.save(feat_file, np.concatenate([p["features"] for p in parts]))
    return stats, arg, conf, np.load(feat_file, mmap_mode="r")


@torch.no_grad()
def user_features(target: str, rows) -> torch.Tensor:
    """Relevance-encoder features of the user's labelled images (centre 224 of the cached 256 image)."""
    enc = feature_encoder(torch.load(Path(PATHS["weights_dir"]) / "relevance_encoder_resnet18.pt", map_location="cpu")["backbone"]).cuda().eval()
    return torch.cat([torch.nn.functional.normalize(enc(normalise(torch.from_numpy(np.stack(
        [np.ascontiguousarray(image(target, r)[16:240, 16:240]) for r in rows[i:i + 256]])).cuda(), channels_last=False)), dim=1)
        for i in range(0, len(rows), 256)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("target"); ap.add_argument("--out", default="", help="default data/<target>/selection")
    a = ap.parse_args(); t = a.target; cfg, rule = RECIPE["filter"], RECIPE["selection_rule"]; C = meta(t)["classes"]
    stats, arg, conf, feats = load_scores(t); names = pool_names(); assert len(names) == len(arg)
    rows, labels = load_split(t, 40)
    ref = np.array([quality_stats(np.ascontiguousarray(image(t, r)[16:240, 16:240])) for r in rows])
    quality = quality_mask(stats, ref, cfg["quality"])
    rel = own = None
    if feats is not None:
        uf = user_features(t, rows); rel = relevance(feats, uf, cfg["relevance_topk"])
        own = exemplar_owner(feats, uf, labels, arg, np.flatnonzero(quality))
    out = Path(a.out) if a.out else DATA_DIR / t / "selection"
    summary = {"target": t, "classes": C, "quality_pass_share": float(quality.mean())}
    if rel is not None:
        summary["relevance_pool_median"] = float(np.median(rel))
        summary.update(selection_statistics(rel, arg, C, cfg["size"]))
    summary["chosen_filter"] = choose_filter(summary, rule) if rel is not None else "CBF"
    for size in (cfg["size"], cfg["selftrain_pool_size"]):
        filters = [("CBF", class_balanced(arg, conf, quality, C, size))]
        if rel is not None:
            filters += [("RCB", relevance_first(rel, arg, conf, quality, C, size, cfg["rcb_candidate_factor"])),
                        ("CEB", class_exemplar_balanced(arg, conf, quality, own, labels, C, size)),
                        ("RCEB", relevance_exemplar_balanced(rel, arg, conf, quality, own, labels, C, size,
                                                             cfg["rcb_candidate_factor"]))]
        for kind, sel in filters:
            write_json(out / f"{kind}_{size}.json", {"target": t, "filter": kind, "images": int(len(sel)),
                                                     "relative_path": [names[i] for i in sel]})
            counts = np.bincount(arg[sel], minlength=C)
            summary[f"{kind}_{size}"] = {"per_class_min_max": [int(counts.min()), int(counts.max())]}
            if rel is not None:
                summary[f"{kind}_{size}"]["relevance_median"] = float(np.median(rel[sel]))
    write_json(out / "selection.json", summary); print(summary)


if __name__ == "__main__":
    main()
