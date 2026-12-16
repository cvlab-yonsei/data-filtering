"""User (target) datasets: raw readers, the 256x256 pixel cache, splits, and fine-tuning / evaluation streams.

Cache layout (cache/targets/<name>/): pixels.bin + offsets.npy + shapes.npy, one 256x256 RGB image per row
(short side 256, centre crop). Splits (data/<name>/splits/*.json) list cache rows and class indices.
"""
from __future__ import annotations

import glob
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data_loader.transforms import square256, square_crop_box
from utils.common import PATHS, derive_seed

DATA_DIR = Path(PATHS.get("data_dir", "data"))
CACHE_DIR = Path(PATHS.get("cache_dir", "cache")) / "targets"
TARGETS = ("food101", "pets", "cub", "flowers102", "caltech256", "dtd", "eurosat", "aircraft")
NEW_HF = {"resisc45": 45, "stanford_cars": 196, "sun397": 397, "gtsrb": 43, "stl10": 10, "cifar100": 100, "caltech101": 102, "mini_imagenet": 100, "animals10": 10, "intel_scene": 6, "office_home": 65}   # Hugging Face parquet (tanganke/*)
LABEL_COUNTS = (10, 20, 40, 80, 160, 320, 640)  # labelled images per class with a split file


# --- raw datasets -------------------------------------------------------------------------------------------
def _parquet(pattern):
    import pyarrow.parquet as pq
    out = []
    for f in sorted(glob.glob(str(Path(PATHS["hf_root"]) / pattern))):
        t = pq.read_table(f, columns=["image", "label"]).to_pydict()
        out += [(im["bytes"], int(l)) for im, l in zip(t["image"], t["label"])]
    return out


def _folders(root, exclude=()):
    classes = sorted(d.name for d in Path(root).iterdir() if d.is_dir() and d.name not in exclude)
    items = {c: sorted(str(p) for p in (Path(root) / c).iterdir() if p.is_file()) for c in classes}
    return classes, items


def read_raw(name):
    """-> (n_classes, {"train": [(source, label)], "val": [...] or None, "test": [...]})."""
    if name == "pets":
        return 37, {"train": _parquet("pets/data/train-*.parquet"), "val": None, "test": _parquet("pets/data/test-*.parquet")}
    if name == "dtd":
        return 47, {"train": _parquet("dtd/data/train-*.parquet"), "val": None, "test": _parquet("dtd/data/test-*.parquet")}
    if name == "flowers102":
        return 102, {"train": _parquet("flowers102/data/train-*.parquet"), "val": _parquet("flowers102/data/validation-*.parquet"),
                     "test": _parquet("flowers102/data/test-*.parquet")}
    if name == "aircraft":
        return 100, {"train": _parquet("aircraft_train/data/train-*.parquet"), "val": None, "test": _parquet("aircraft_test/data/test-*.parquet")}
    if name in NEW_HF:
        return NEW_HF[name], {"train": _parquet(f"{name}/data/train-*.parquet"), "val": None, "test": _parquet(f"{name}/data/test-*.parquet")}
    if name == "food101":
        return 101, {"train": _parquet("food101/data/train-*.parquet"), "val": None, "test": _parquet("food101/data/validation-*.parquet")}
    if name == "cub":
        r = Path(PATHS["cub_root"])
        paths = dict(l.split() for l in (r / "images.txt").read_text().splitlines())
        lab = {k: int(v) - 1 for k, v in (l.split() for l in (r / "image_class_labels.txt").read_text().splitlines())}
        tr = {k: v == "1" for k, v in (l.split() for l in (r / "train_test_split.txt").read_text().splitlines())}
        items = lambda keep: [(str(r / "images" / paths[k]), lab[k]) for k in sorted(paths, key=int) if tr[k] == keep]
        return 200, {"train": items(True), "val": None, "test": items(False)}
    if name in ("caltech256", "eurosat"):
        root = PATHS["caltech256_root"] if name == "caltech256" else PATHS["eurosat_root"]
        classes, items = _folders(root, exclude=("257.clutter",))
        rng = np.random.default_rng(derive_seed(45, "target_heldout_test", name)); n_test = 20 if name == "caltech256" else 500
        train, test = [], []
        for c, cls in enumerate(classes):
            perm = rng.permutation(len(items[cls]))
            test += [(items[cls][i], c) for i in perm[:n_test]]; train += [(items[cls][i], c) for i in perm[n_test:]]
        return len(classes), {"train": train, "val": None, "test": test}
    raise SystemExit(f"unknown target {name}")


def cache_view(src) -> np.ndarray:
    """Raw image (bytes or path) -> cached 256x256 RGB view."""
    with Image.open(io.BytesIO(src) if isinstance(src, bytes) else src) as h:
        return square256(np.asarray(h.convert("RGB"), dtype=np.uint8))


# --- cache and splits ---------------------------------------------------------------------------------------
_POOL: dict = {}


def image(target: str, row: int) -> np.ndarray:
    """One cached 256x256 RGB array (the cache is memory-mapped once per worker)."""
    if _POOL.get("target") != target:
        d = CACHE_DIR / target
        _POOL.update(target=target, pixels=np.memmap(d / "pixels.bin", dtype=np.uint8, mode="r"),
                     offsets=np.load(d / "offsets.npy"), shapes=np.load(d / "shapes.npy"))
    h, w, c = (int(v) for v in _POOL["shapes"][row])
    return np.asarray(_POOL["pixels"][int(_POOL["offsets"][row]):int(_POOL["offsets"][row + 1])]).reshape(h, w, c)


def meta(target: str) -> dict:
    return json.loads((DATA_DIR / target / "splits/META.json").read_text())


def split_file(labels: int) -> str:
    return f"labelled_{labels}.json"


def load_split(target: str, name: str):
    """(cache rows, class indices) of data/<target>/splits/<name>; `name` may be a number of labelled images per class (int)."""
    fname = split_file(name) if isinstance(name, int) else name
    payload = json.loads((DATA_DIR / target / "splits" / fname).read_text())
    return payload["pool_row"], np.asarray(payload["class_index"], dtype=np.int64)


def epochs_for(n_labelled: int, recipe: dict) -> int:
    """Fixed fine-tuning horizon: about 6,840 steps of 64 images (epoch_steps x batch / n_labelled), clipped to [30, 200] epochs."""
    ft = recipe["finetune"]
    return min(ft["epochs_max"], max(ft["epochs_min"], round(ft["epoch_steps"] * ft["batch"] / n_labelled)))


# --- streams --------------------------------------------------------------------------------------------------
class TrainStream(Dataset):
    """Labelled images in a pre-drawn order with position-seeded square crops and flips."""

    def __init__(self, target, rows, labels, order, seed, scale, crop=224):
        self.target, self.rows, self.labels, self.order, self.seed, self.scale, self.crop = target, rows, labels, order, seed, scale, crop

    def __len__(self):
        return int(self.order.size)

    def __getitem__(self, position):
        index = int(self.order[position])
        rng = np.random.default_rng(derive_seed(self.seed, "finetune_augment", position))
        array = image(self.target, self.rows[index])
        top, left, edge = square_crop_box(array.shape[0], rng, self.scale)
        view = np.asarray(Image.fromarray(array).resize((self.crop, self.crop), Image.BICUBIC,
                                                        box=(left, top, left + edge, top + edge)), dtype=np.uint8)
        if rng.random() < 0.5:
            view = view[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(view)), int(self.labels[index])


class EvalStream(Dataset):
    """Development / test images under the centre 224 view of the cached 256 image."""

    def __init__(self, target, rows, labels, crop=224):
        self.target, self.rows, self.labels, self.crop = target, rows, labels, crop

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, position):
        array = image(self.target, self.rows[position]); o = (array.shape[0] - self.crop) // 2
        patch = Image.fromarray(array).crop((o, o, o + self.crop, o + self.crop))
        return torch.from_numpy(np.asarray(patch, dtype=np.uint8).copy()), int(self.labels[position])
