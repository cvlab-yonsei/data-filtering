"""Build the web-image pool from any folder of web-crawled images.

Steps (images are visited in sorted path order; within a duplicate group the first image is kept):
  1. drop files that cannot be decoded;
  2. exact duplicates: identical file bytes (SHA-256);
  3. near duplicates: pHash within Hamming distance 4 (also catches re-encoded and resized copies);
  4. leakage: images within pHash distance 4 of any image of the user datasets (all splits, original and mirrored),
     so no evaluation image or its near copy is used for pretraining;
  5. random subsets of the pool for the baselines (sizes from configs/recipe.json).
Outputs: data/web/pool.json, data/web/random_<n>.json, data/web/POOL_BUILD.json.

usage: python build_pool.py --root /dataset/CC3M --pattern "images/*.jpg" --protect food101 pets cub flowers102 caltech256
"""
from __future__ import annotations

import argparse
import functools
import glob
import hashlib
import io
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from data_loader.target import read_raw
from utils.common import PATHS, RECIPE, derive_seed, write_json
from utils.image_hash import BandIndex, phash

def describe(rel: str, root: Path):
    """(sha256, pHash) of one web image, or None when it cannot be decoded."""
    try:
        data = (root / rel).read_bytes()
        with Image.open(io.BytesIO(data)) as h:
            return hashlib.sha256(data).hexdigest(), phash(h)
    except Exception:
        return None


def protected_hashes(src) -> list[int]:
    """pHash of a user-dataset image and of its mirror image."""
    with Image.open(io.BytesIO(src) if isinstance(src, bytes) else src) as h:
        img = h.convert("RGB")
        return [phash(img), phash(ImageOps.mirror(img))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=PATHS["web_root"], help="folder of web images (default: web_root in configs/paths.json)")
    ap.add_argument("--pattern", default="**/*.jpg", help="glob, relative to --root")
    ap.add_argument("--protect", nargs="*", default=[], help="user datasets whose images must not appear in the pool")
    ap.add_argument("--radius", type=int, default=4); ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    root = Path(a.root)
    names = sorted(str(Path(p).relative_to(root)) for p in glob.glob(str(root / a.pattern), recursive=True))
    print("files", len(names), flush=True)
    with Pool(a.workers) as pool:
        desc = pool.map(functools.partial(describe, root=root), names, chunksize=256)
    report = {"root": str(root), "pattern": a.pattern, "files": len(names), "removed": {}}

    ok = [i for i, d in enumerate(desc) if d is not None]
    report["removed"]["undecodable"] = len(names) - len(ok)
    seen, keep = set(), []
    for i in ok:
        if desc[i][0] not in seen:
            seen.add(desc[i][0]); keep.append(i)
    report["removed"]["exact_duplicate"] = len(ok) - len(keep)

    index = BandIndex(radius=a.radius); kept = []
    for i in keep:                                          # greedy: keep an image unless a kept one is within radius
        if not index.neighbours(desc[i][1]):
            kept.append(i); index.add(desc[i][1])
    report["removed"]["near_duplicate"] = len(keep) - len(kept)

    if a.protect:
        sources = []
        for t in a.protect:
            _, sp = read_raw(t)
            sources += [src for split in sp.values() if split for src, _ in split]
        with Pool(a.workers) as pool:
            prot = BandIndex([h for hs in pool.map(protected_hashes, sources, chunksize=64) for h in hs], a.radius)
        before = len(kept)
        kept = [i for i in kept if not prot.neighbours(desc[i][1])]
        report["removed"]["overlaps_user_datasets"] = before - len(kept)
        report["protected_datasets"] = a.protect

    pool_names = [names[i] for i in kept]
    out = Path(PATHS["data_dir"]) / "web"
    write_json(out / "pool.json", {"images": len(pool_names), "relative_path": pool_names})
    rng = np.random.default_rng(derive_seed("web_random"))
    order = rng.permutation(len(pool_names))
    for n in (RECIPE["filter"]["size"], RECIPE["filter"]["selftrain_pool_size"]):
        sel = np.sort(order[:n])
        write_json(out / f"random_{n}.json", {"images": int(len(sel)), "relative_path": [pool_names[i] for i in sel]})
    report["pool"] = len(pool_names)
    write_json(out / "POOL_BUILD.json", report); print(report)


if __name__ == "__main__":
    main()
