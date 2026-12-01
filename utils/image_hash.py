"""Perceptual hashing (64-bit DCT pHash) and near-duplicate search by banded Hamming distance."""
from __future__ import annotations

import numpy as np
from PIL import Image

HASH_SIDE, DCT_SIDE = 8, 32
BANDS = (13, 13, 13, 13, 12)   # two 64-bit hashes within Hamming distance 4 agree on at least one band


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n).reshape(-1, 1); x = np.arange(n).reshape(1, -1)
    m = np.cos(np.pi * (2 * x + 1) * k / (2 * n)); m[0, :] *= np.sqrt(1 / n); m[1:, :] *= np.sqrt(2 / n)
    return m


_DCT = _dct_matrix(DCT_SIDE)


def phash(image: Image.Image) -> int:
    """64-bit pHash: 32x32 grayscale DCT, low 8x8 block (DC excluded from the median) thresholded at its median."""
    gray = np.asarray(image.convert("L").resize((DCT_SIDE, DCT_SIDE), Image.BILINEAR), dtype=np.float64)
    block = (_DCT @ gray @ _DCT.T)[:HASH_SIDE, :HASH_SIDE].copy()
    dc = block[0, 0]; block[0, 0] = 0.0
    bits = (block > np.median(block[block != dc])).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def band_keys(value: int) -> list[tuple[int, int]]:
    keys, shift = [], 0
    for b, width in enumerate(BANDS):
        keys.append((b, (value >> shift) & ((1 << width) - 1))); shift += width
    return keys


def popcount64(x: np.ndarray) -> np.ndarray:
    """Number of set bits of each uint64."""
    x = np.ascontiguousarray(x, dtype=np.uint64)
    return np.unpackbits(x.view(np.uint8)).reshape(-1, 64).sum(1).astype(np.int64)


class BandIndex:
    """Hashes indexed by band, for the query 'which indexed hashes lie within Hamming distance `radius` of h?'."""

    def __init__(self, hashes=(), radius: int = 4):
        self.radius, self.buckets, self.hashes = radius, {}, []
        for h in hashes:
            self.add(h)

    def add(self, h: int) -> None:
        for key in band_keys(int(h)):
            self.buckets.setdefault(key, []).append(len(self.hashes))
        self.hashes.append(int(h))

    def neighbours(self, h: int) -> list[int]:
        cand = sorted({i for key in band_keys(h) for i in self.buckets.get(key, ())})
        if not cand:
            return []
        values = np.asarray([self.hashes[i] for i in cand], dtype=np.uint64)
        return [c for c, d in zip(cand, popcount64(values ^ np.uint64(h))) if d <= self.radius]
