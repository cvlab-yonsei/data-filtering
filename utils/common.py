"""Seeds, digests, JSON records and configuration shared by every stage."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def derive_seed(*parts) -> int:
    """A deterministic 31-bit seed from any tuple of values.

    The "phase39" prefix is kept from the original experiments so that every split, augmentation and
    initialisation is reproduced exactly; changing it changes all results.
    """
    text = "|".join(str(part) for part in ("phase39", *parts))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "big") & 0x7FFFFFFF


def canonical_state_digest(state) -> str:
    """Digest over sorted (name, dtype, shape, bytes) of a state dict."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name]
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fh(path) -> str:
    """SHA256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_hash(values) -> str:
    """Hash of a numpy array's dtype, shape and bytes."""
    payload = f"{values.dtype}|{values.shape}|".encode() + values.tobytes()
    return hashlib.sha256(payload).hexdigest()


def write_json(path, payload: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1) + "\n")


def record(path, payload: dict) -> None:
    """Write one result record and echo its head."""
    write_json(path, payload)
    print(json.dumps(payload, indent=1)[:2000], flush=True)


def _resolve(value):
    if isinstance(value, str) and value.startswith("./"):
        return str((ROOT / value[2:]).resolve())
    return value


def load_config(name: str) -> dict:
    """configs/<name>.json with "./"-relative paths resolved against the repository root."""
    payload = json.loads((ROOT / "configs" / f"{name}.json").read_text())
    return {k: (_resolve(v) if not isinstance(v, dict) else {kk: _resolve(vv) for kk, vv in v.items()})
            for k, v in payload.items()}


PATHS = load_config("paths") if (ROOT / "configs/paths.json").exists() else {}
RECIPE = load_config("recipe") if (ROOT / "configs/recipe.json").exists() else {}
