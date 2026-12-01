"""One pass over (a shard of) the web pool under the scoring view (short side 256, centre 224): quality statistics of
every image, relevance-encoder features (fp32, L2-normalised; dataset-independent) and, for each user dataset, its
scorer's predicted class (int16) and max softmax (float16)."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data_loader.transforms import normalise
from data_loader.web import ScoringView


@torch.no_grad()
def score_shard(names: list[str], scorers: dict, encoder: nn.Module | None = None, workers: int = 8, batch: int = 512) -> dict:
    n = len(names)
    out = {"stats": np.zeros((n, 4), np.float32)}
    if encoder is not None:
        out["features"] = np.zeros((n, 512), np.float32)
    for t in scorers:
        out[f"{t}__argmax"] = np.zeros(n, np.int16); out[f"{t}__conf"] = np.zeros(n, np.float16)
    for x, idx, s in DataLoader(ScoringView(names), batch_size=batch, num_workers=workers, pin_memory=True):
        i = idx.numpy(); out["stats"][i] = s.numpy(); x = x.cuda(non_blocking=True)
        if scorers:
            xs = normalise(x)
            with torch.autocast("cuda", dtype=torch.float16):
                for t, m in scorers.items():
                    p = torch.softmax(m(xs).float(), 1); c, k = p.max(1)
                    out[f"{t}__argmax"][i] = k.cpu().numpy().astype(np.int16); out[f"{t}__conf"][i] = c.cpu().numpy().astype(np.float16)
        if encoder is not None:
            out["features"][i] = nn.functional.normalize(encoder(normalise(x, channels_last=False)), dim=1).cpu().numpy()
    return out
