"""The web-image pool: image lists, decoding (optional raw-pixel cache), and the datasets that read it.

Any folder of web-crawled images can serve as the pool (`web_root` in configs/paths.json); build_pool.py turns it
into data/web/pool.json. Image lists store paths relative to `web_root`.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data_loader.transforms import LOCAL_SCALE, centre_view, rrc_box, square256
from utils.common import PATHS, derive_seed

WEB_ROOT = Path(PATHS.get("web_root", "/dataset/web"))
DATA_DIR = Path(PATHS.get("data_dir", "data"))
POOL_LIST = DATA_DIR / "web/pool.json"


def load_list(path) -> list[str]:
    """Relative paths of an image list (data/web/*.json or a filter output under data/<dataset>/selection/)."""
    return json.loads(Path(path).read_text())["relative_path"]


def pool_names() -> list[str]:
    return load_list(POOL_LIST)


# --- decoding: the optional raw-pixel cache stores np.asarray(Image.open(file).convert("RGB")) ---------
_CACHE: dict = {}
USE_CACHE = False


def decode(name: str) -> np.ndarray:
    """RGB uint8 array of one web image; identical pixels whether read from the cache or the file."""
    if USE_CACHE:
        if "pixels" not in _CACHE:
            root = Path(PATHS["ssl_cache_dir"])
            if (root / "paths.json").exists():
                _CACHE["pixels"] = np.memmap(root / "pixels.bin", dtype=np.uint8, mode="r")
                _CACHE["offsets"] = np.load(root / "offsets.npy")
                _CACHE["shapes"] = np.load(root / "shapes.npy")
                _CACHE["row"] = {n: i for i, n in enumerate(json.loads((root / "paths.json").read_text()))}
            else:
                _CACHE["row"] = {}
        i = _CACHE["row"].get(name)
        if i is not None:
            h, w, c = (int(v) for v in _CACHE["shapes"][i])
            return np.asarray(_CACHE["pixels"][int(_CACHE["offsets"][i]):int(_CACHE["offsets"][i + 1])]).reshape(h, w, c)
    with Image.open(io.BytesIO((WEB_ROOT / name).read_bytes())) as handle:
        return np.asarray(handle.convert("RGB"), dtype=np.uint8)


class DrawStream(Dataset):
    """SSL draw stream: draw i is image order[i] with two seeded 224 views (+ `local_crops` 96 px views).

    The image order is a seeded permutation repeated until `draws`; every crop, flip and photometric parameter
    is seeded by (seed, position), so a run is reproducible regardless of the number of data-loader workers.
    """

    def __init__(self, names, seed, draws, local_crops=0, crop=224, local_size=96):
        self.names, self.seed, self.draws, self.local_crops = names, seed, draws, local_crops
        self.crop, self.local_size = crop, local_size
        order = np.random.default_rng(derive_seed(seed, "draw_order")).permutation(len(names))
        self.order = np.concatenate([order] * int(np.ceil(draws / len(names))))[:draws]

    def __len__(self):
        return self.draws

    def _view(self, image, rng, size, scale=None):
        top, left, height, width = rrc_box(image.width, image.height, rng, **({"scale": scale} if scale else {}))
        patch = image.resize((size, size), Image.BICUBIC, box=(int(left), int(top), int(left + width), int(top + height)))
        array = np.asarray(patch, dtype=np.uint8)
        if rng.random() < 0.5:
            array = array[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(array))

    def __getitem__(self, position):
        image = Image.fromarray(decode(self.names[int(self.order[position])]))
        views = [self._view(image, np.random.default_rng(derive_seed(self.seed, "augment", position, v)), self.crop)
                 for v in (0, 1)]
        params = torch.from_numpy(np.stack([
            np.random.default_rng(derive_seed(self.seed, "photometry", position, v)).random(8).astype(np.float32)
            for v in (0, 1)]))
        if not self.local_crops:
            return views[0], views[1], params
        locals_ = [self._view(image, np.random.default_rng(derive_seed(self.seed, "augment_local", position, j)),
                              self.local_size, LOCAL_SCALE) for j in range(self.local_crops)]
        lparams = [np.random.default_rng(derive_seed(self.seed, "photometry_local", position, j)).random(8).astype(np.float32)
                   for j in range(self.local_crops)]
        return views[0], views[1], params, torch.stack(locals_), torch.from_numpy(np.stack(lparams))


class CentreView(Dataset):
    """Web images under the scoring view (short side 256, centre 224) -> (uint8 HWC, index)."""

    def __init__(self, names, full256=False):
        self.names, self.full256 = names, full256

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        a = decode(self.names[i])
        return torch.from_numpy((square256(a) if self.full256 else centre_view(a)).copy()), i


def quality_stats(view: np.ndarray) -> tuple[int, float]:
    """16-level colour count of a 56 px thumbnail, and the share of near-constant 8x8 blocks (224 view)."""
    thumb = np.asarray(Image.fromarray(view).resize((56, 56), Image.BILINEAR)) // 16
    colours = len(np.unique(thumb.reshape(-1, 3) @ np.array([256, 16, 1])))
    g = view.astype(np.float32).mean(2).reshape(28, 8, 28, 8).std(axis=(1, 3))
    return colours, float((g < 2.0).mean())


class ScoringView(Dataset):
    """Web images for one scoring pass: centre view, index, [min side, aspect, colours, flat share]."""

    def __init__(self, names):
        self.names = names

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        with Image.open(io.BytesIO((WEB_ROOT / self.names[i]).read_bytes())) as h:
            size = h.size
            v = centre_view(np.asarray(h.convert("RGB"), dtype=np.uint8))
        c, f = quality_stats(v)
        return torch.from_numpy(v.copy()), i, torch.tensor([min(size), max(size) / min(size), c, f], dtype=torch.float32)
