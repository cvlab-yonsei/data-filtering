"""Build a user dataset's 256x256 pixel cache and its splits.

Split rule (seeded by derive_seed(45, "target_split", name)), per class over a permutation of the official train split:
  labelled 40 = perm[:40], development = perm[40:60]            (if the class has > 40 train images)
  labelled    = perm[5:],  development = perm[:5]               (if it has <= 40)
  labelled 40 = perm[:40], development = official validation    (if the dataset has one)
  test        = official test (Caltech-256 / EuroSAT: 20 / 500 per class held out first)
Other numbers of labelled images per class (labelled_<N>.json): 10 and 20 are the first 10 / 20 of each class's 40;
with --max-labels > 40 (datasets without an official validation split), 80 / 160 / ... add perm[60:] images, appended
to the end of the cache.

usage: python prepare_target.py food101 --max-labels 640
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from data_loader.target import CACHE_DIR, DATA_DIR, LABEL_COUNTS, cache_view, read_raw
from utils.common import derive_seed, write_json


def write_split(path, name, rows, labels, budget):
    """One split file (compact JSON: the row lists are long)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"target": name, "images": len(rows), "budget_per_class": budget,
                                "pool_row": [int(r) for r in rows], "class_index": [int(l) for l in labels]}) + "\n")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--max-labels", type=int, default=40)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--cache-dir", default=""); ap.add_argument("--data-dir", default=""); a = ap.parse_args()
    name = a.name; cache = Path(a.cache_dir or CACHE_DIR) / name; splits = Path(a.data_dir or DATA_DIR) / name / "splits"; cache.mkdir(parents=True, exist_ok=True)
    n_cls, sp = read_raw(name); rng = np.random.default_rng(derive_seed(45, "target_split", name))
    by_c = {c: [] for c in range(n_cls)}
    for i, (_, l) in enumerate(sp["train"]):
        by_c[l].append(i)
    lab, dev, extra = [], [], {}
    for c in range(n_cls):
        perm = [by_c[c][i] for i in rng.permutation(len(by_c[c]))]
        if sp["val"] is not None:
            lab += perm[:40]
        elif len(perm) > 40:
            lab += perm[:40]; dev += perm[40:60]; extra[c] = perm[60:]
        else:
            lab += perm[5:]; dev += perm[:5]
    order = [("train", i) for i in lab] + [("train", i) for i in dev]
    if sp["val"] is not None:
        order += [("val", i) for i in range(len(sp["val"]))]
    order += [("test", i) for i in range(len(sp["test"]))]
    base = len(order)
    add = [(c, i) for c in range(n_cls) for i in extra.get(c, [])[: max(0, a.max_labels - 40)]]
    order += [("train", i) for _, i in add]
    with Pool(a.workers) as pool:
        arrays = pool.map(cache_view, [sp[s][i][0] for s, i in order], chunksize=64)
    labels = [sp[s][i][1] for s, i in order]
    offsets = np.zeros(len(arrays) + 1, np.int64); offsets[1:] = np.cumsum([x.size for x in arrays])
    with open(cache / "pixels.bin", "wb") as f:
        for x in arrays:
            f.write(x.tobytes())
    np.save(cache / "offsets.npy", offsets); np.save(cache / "shapes.npy", np.array([x.shape for x in arrays], np.int64))

    n_lab = len(lab); n_dev = len(dev) if sp["val"] is None else len(sp["val"])
    write_split(splits / "labelled_40.json", name, range(n_lab), labels[:n_lab], 40)
    write_split(splits / "development.json", name, range(n_lab, n_lab + n_dev), labels[n_lab:n_lab + n_dev], None)
    write_split(splits / "test.json", name, range(n_lab + n_dev, base), labels[n_lab + n_dev:base], None)
    l1 = {c: [r for r in range(n_lab) if labels[r] == c] for c in range(n_cls)}
    ex = {c: [] for c in range(n_cls)}
    for j, (c, _) in enumerate(add):
        ex[c].append(base + j)
    for k in LABEL_COUNTS:
        if k == 40 or k > a.max_labels or (k > 40 and not add):
            continue
        rows = [r for c in range(n_cls) for r in (l1[c][:k] if k < 40 else l1[c] + ex[c][:k - 40])]
        write_split(splits / f"labelled_{k}.json", name, rows, [labels[r] for r in rows], k)
    per = np.bincount(labels[:n_lab], minlength=n_cls)
    write_json(splits / "META.json", {"target": name, "classes": n_cls, "labelled": n_lab, "development": n_dev,
        "test": base - n_lab - n_dev, "labelled_per_class_min_max": [int(per.min()), int(per.max())],
        "dev_source": "official validation" if sp["val"] is not None else "held out of train",
        "test_source": "official test" if name not in ("caltech256", "eurosat") else "held out per class"})
    print(name, "cache rows", len(order), "labelled", n_lab, "dev", n_dev, "test", base - n_lab - n_dev)


if __name__ == "__main__":
    main()
