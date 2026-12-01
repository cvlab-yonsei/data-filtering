"""Quality rule and the class-balanced filter (CBF).

Inputs, per web image of the pool (in pool order):
  arg, conf   predicted class and max softmax of the user-data scorer   (score_pool.py)
  stats       [min side, aspect, colour count, flat share]              (score_pool.py)
"""
from __future__ import annotations

import numpy as np


def quality_mask(stats: np.ndarray, ref_stats: np.ndarray, q: dict) -> np.ndarray:
    """Remove small / elongated images, and images with fewer colours or more flat area than the user's images."""
    return ((stats[:, 0] >= q["min_side"]) & (stats[:, 1] <= q["max_aspect"])
            & (stats[:, 2] >= np.percentile(ref_stats[:, 0], q["colour_percentile"]))
            & (stats[:, 3] <= np.percentile(ref_stats[:, 1], q["flat_percentile"])))


def quotas(size: int, n_classes: int) -> np.ndarray:
    q = np.full(n_classes, size // n_classes); q[: size - q.sum()] += 1
    return q


def class_balanced(arg, conf, quality, n_classes: int, size: int) -> np.ndarray:
    """CBF: per predicted class, the most confident quality-passing images up to an equal quota; any shortfall is
    filled with the most confident remaining quality-passing images."""
    q = quotas(size, n_classes); rows = []
    for c in range(n_classes):
        cand = np.flatnonzero((arg == c) & quality); rows += cand[np.argsort(-conf[cand], kind="stable")][: q[c]].tolist()
    rows = np.unique(np.array(rows, np.int64))
    if len(rows) < size:
        free = np.flatnonzero(quality); free = free[~np.isin(free, rows)]
        rows = np.concatenate([rows, free[np.argsort(-conf[free], kind="stable")][: size - len(rows)]])
    return np.sort(rows[:size])
