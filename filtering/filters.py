"""Quality rule, relevance score, the filters (class-balanced CBF, relevance-first class-balanced RCB, class- and
exemplar-balanced CEB, relevance-first class- and exemplar-balanced RCEB) and the training-free rule that chooses a
filter for each user dataset.

Inputs, per web image of the pool (in pool order):
  arg, conf   predicted class and max softmax of the user-data scorer   (score_pool.py)
  stats       [min side, aspect, colour count, flat share]              (score_pool.py)
  rel         relevance: mean of the top-k cosine similarities to the user's labelled images in the relevance
              encoder's feature space                                    (relevance())
  owner       index of the most similar labelled image of the predicted class   (exemplar_owner())
"""
from __future__ import annotations

import numpy as np
import torch


def quality_mask(stats: np.ndarray, ref_stats: np.ndarray, q: dict) -> np.ndarray:
    """Remove small / elongated images, and images with fewer colours or more flat area than the user's images."""
    return ((stats[:, 0] >= q["min_side"]) & (stats[:, 1] <= q["max_aspect"])
            & (stats[:, 2] >= np.percentile(ref_stats[:, 0], q["colour_percentile"]))
            & (stats[:, 3] <= np.percentile(ref_stats[:, 1], q["flat_percentile"])))


@torch.no_grad()
def relevance(pool_features: np.ndarray, user_features: torch.Tensor, topk: int = 10, chunk: int = 20_000) -> np.ndarray:
    """Mean of the top-k cosine similarities between each web image and the user's labelled images (L2-normalised)."""
    rel = np.empty(pool_features.shape[0], np.float32); k = min(topk, user_features.shape[0])
    for s in range(0, pool_features.shape[0], chunk):
        sim = torch.from_numpy(np.asarray(pool_features[s:s + chunk])).to(user_features.device) @ user_features.T
        rel[s:s + chunk] = sim.topk(k, dim=1).values.mean(1).cpu().numpy()
    return rel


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


@torch.no_grad()
def exemplar_owner(pool_features: np.ndarray, user_features: torch.Tensor, user_labels, arg, rows,
                   chunk: int = 50_000) -> np.ndarray:
    """For each web image in `rows`: the index of its most similar labelled image among those of its predicted class
    (cosine in the relevance encoder's feature space); -1 for the other web images."""
    own = np.full(len(arg), -1, np.int64); u = user_features.half()
    lab = torch.as_tensor(np.asarray(user_labels), device=u.device); rows = np.sort(np.asarray(rows))
    for s in range(0, len(rows), chunk):
        b = rows[s:s + chunk]; sim = (torch.from_numpy(np.asarray(pool_features[b])).half().to(u.device) @ u.T).float()
        sim[lab[None, :] != torch.as_tensor(arg[b], device=u.device)[:, None]] = -9
        own[b] = sim.argmax(1).cpu().numpy()
    return own


def _round_robin(cand, owner, exemplars, quota: int) -> list:
    """Take up to `quota` images from `cand` (already in preference order), one per labelled image in turn: each
    labelled image takes its own images (owner) in that order; labelled images that run out are skipped."""
    queues = [cand[owner[cand] == e] for e in exemplars]; take = []; depth = 0
    while len(take) < quota and any(depth < len(qu) for qu in queues):
        for qu in queues:
            if depth < len(qu) and len(take) < quota: take.append(int(qu[depth]))
        depth += 1
    return take


def class_exemplar_balanced(arg, conf, quality, owner, user_labels, n_classes: int, size: int) -> np.ndarray:
    """CEB: CBF's equal per-class quotas from the whole quality-passing pool, but each quota is spread over the
    class's labelled images (round robin; every labelled image takes its own web images by confidence) instead of
    going to the most confident images, which crowd around a few labelled images. Any shortfall is filled with the
    most confident remaining quality-passing images, as in CBF."""
    q = quotas(size, n_classes); user_labels = np.asarray(user_labels); rows = []
    for c in range(n_classes):
        cand = np.flatnonzero((arg == c) & quality); cand = cand[np.argsort(-conf[cand], kind="stable")]
        rows += _round_robin(cand, owner, np.flatnonzero(user_labels == c), q[c])
    rows = np.unique(np.array(rows, np.int64))
    if len(rows) < size:
        free = np.flatnonzero(quality); free = free[~np.isin(free, rows)]
        rows = np.concatenate([rows, free[np.argsort(-conf[free], kind="stable")][: size - len(rows)]])
    return np.sort(rows[:size])


def relevance_first(rel, arg, conf, quality, n_classes: int, size: int, factor: int = 3) -> np.ndarray:
    """RCB: candidates = the top factor x size quality-passing images by relevance; inside them the CBF class balance
    (no fill from outside the candidates); the remainder is filled by relevance among the candidates."""
    ranked = np.flatnonzero(quality); ranked = ranked[np.argsort(-rel[ranked], kind="stable")]
    cand = ranked[: factor * size]; q = quotas(size, n_classes); rows = []
    for c in range(n_classes):
        cc = cand[arg[cand] == c]; rows += cc[np.argsort(-conf[cc], kind="stable")][: q[c]].tolist()
    rows = np.array(sorted(set(rows)), np.int64)
    if len(rows) < size:
        rest = cand[~np.isin(cand, rows)]; rows = np.concatenate([rows, rest[: size - len(rows)]])
    return np.sort(rows[:size])


def relevance_exemplar_balanced(rel, arg, conf, quality, owner, user_labels, n_classes: int, size: int,
                                factor: int = 3) -> np.ndarray:
    """RCEB: RCB's candidates (the top factor x size quality-passing images by relevance) and per-class quotas, each
    quota spread over the class's labelled images as in CEB (round robin, by confidence). The remainder is filled by
    relevance among the candidates, as in RCB."""
    ranked = np.flatnonzero(quality); ranked = ranked[np.argsort(-rel[ranked], kind="stable")]
    cand = ranked[: factor * size]; q = quotas(size, n_classes); user_labels = np.asarray(user_labels); rows = []
    for c in range(n_classes):
        cc = cand[arg[cand] == c]; cc = cc[np.argsort(-conf[cc], kind="stable")]
        rows += _round_robin(cc, owner, np.flatnonzero(user_labels == c), q[c])
    rows = np.array(sorted(set(rows)), np.int64)
    if len(rows) < size:
        rest = cand[~np.isin(cand, rows)]; rows = np.concatenate([rows, rest[: size - len(rows)]])
    return np.sort(rows[:size])


def selection_statistics(rel, arg, n_classes: int, size: int) -> dict:
    """Training-free statistics of the `size` web images most similar to the user's data:
    class_coverage = exp(entropy of their predicted-class distribution) / classes  (1 = perfectly even);
    relevance_lift = their median relevance - the pool's median relevance."""
    top = np.argsort(-rel)[:size]
    p = np.bincount(arg[top], minlength=n_classes).astype(float); p = p / p.sum(); p = p[p > 0]
    return {"class_coverage": float(np.exp(-(p * np.log(p)).sum()) / n_classes),
            "relevance_lift": float(np.median(rel[top]) - np.median(rel))}


def choose_filter(stats: dict, rule: dict) -> str:
    """RCB when the web images similar to the user's data are far more similar than the rest of the pool (close matches
    are plentiful, so confidence order inside the relevance candidates is enough); RCEB when they are spread over the
    classes and clearly more similar; otherwise CEB."""
    if stats["relevance_lift"] >= rule["rcb_relevance_lift_min"]:
        return "RCB"
    ok = stats["class_coverage"] >= rule["class_coverage_min"] and stats["relevance_lift"] >= rule["relevance_lift_min"]
    return "RCEB" if ok else "CEB"
