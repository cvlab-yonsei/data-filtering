"""Select web images for one user dataset with the class-balanced filter (CBF).

Reads the scored pool (score_pool.py) and the dataset's labelled images (for the quality thresholds), and writes
data/<dataset>/selection/CBF_<n>.json for the SSL subset (73,937 images) and the self-training pool (141,726 images),
plus selection.json (per-class counts).

usage: python build_filter.py food101
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np

from data_loader.target import DATA_DIR, image, load_split, meta
from data_loader.web import pool_names, quality_stats
from filtering.filters import class_balanced, quality_mask
from utils.common import PATHS, RECIPE, array_hash, write_json


def load_scores(target: str):
    shards = sorted(glob.glob(str(Path(PATHS["work_dir"]) / "scores/shard*.npz")))
    if not shards:
        raise SystemExit("run score_pool.py first")
    parts = [np.load(s) for s in shards]
    stats = np.concatenate([p["stats"] for p in parts])
    arg = np.concatenate([p[f"{target}__argmax"] for p in parts]).astype(np.int64)
    conf = np.concatenate([p[f"{target}__conf"] for p in parts]).astype(np.float32)
    return stats, arg, conf


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("target"); ap.add_argument("--out", default="", help="default data/<target>/selection")
    a = ap.parse_args(); t = a.target; cfg = RECIPE["filter"]; C = meta(t)["classes"]
    stats, arg, conf = load_scores(t); names = pool_names(); assert len(names) == len(arg)
    rows, _ = load_split(t, 40)
    ref = np.array([quality_stats(np.ascontiguousarray(image(t, r)[16:240, 16:240])) for r in rows])
    quality = quality_mask(stats, ref, cfg["quality"])
    out = Path(a.out) if a.out else DATA_DIR / t / "selection"
    summary = {"target": t, "classes": C, "quality_pass_share": float(quality.mean())}
    for size in (cfg["size"], cfg["selftrain_pool_size"]):
        sel = class_balanced(arg, conf, quality, C, size)
        write_json(out / f"CBF_{size}.json", {"target": t, "filter": "CBF", "images": int(len(sel)),
                                               "relative_path": [names[i] for i in sel], "pool_index_sha256": array_hash(sel)})
        counts = np.bincount(arg[sel], minlength=C)
        summary[f"CBF_{size}"] = {"per_class_min_max": [int(counts.min()), int(counts.max())]}
    write_json(out / "selection.json", summary); print(summary)


if __name__ == "__main__":
    main()
