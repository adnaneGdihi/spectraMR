"""The on-disk form of one embedding pass: ``analysis/embeddings/{split}_iter{N:08d}.npz``.

Every array loads with ``allow_pickle=False``: identifiers are fixed-width strings, and
the scalars (module path, pooling, arm, split) are 0-d string arrays.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.infrastructure.training.validation_rows import IDENTIFIER_KEYS

__all__ = ["POOLING", "identifier_column", "write_pass"]

POOLING = {
    "real": "spatial_mean",
    "interleaved_complex": "concat(spatial_mean(|z|), spatial_mean(re), spatial_mean(im))",
    "complex": "concat(spatial_mean(|z|), spatial_mean(re), spatial_mean(im))",
}


def _first_per_sample(t: torch.Tensor, n: int) -> torch.Tensor:
    """One value per sample: a ``[B, ...]`` field keeps its first entry per row."""
    return t.reshape(max(1, t.shape[0] if t.ndim else 1), -1)[:n, 0]


def identifier_column(entries: list[dict[str, Any]], key: str) -> np.ndarray:
    """One string per kept row; tensors of the pass move to the host in one transfer."""
    tensors = [
        _first_per_sample(e[key], e["n"]) for e in entries if isinstance(e[key], torch.Tensor)
    ]
    moved = (
        iter(torch.cat([t.to(tensors[0].device) for t in tensors]).cpu().tolist())
        if tensors
        else iter(())
    )
    out: list[str] = []
    for e in entries:
        value, n = e[key], e["n"]
        if isinstance(value, torch.Tensor):
            out.extend(str(next(moved)) for _ in range(n))
        elif isinstance(value, (list, tuple)):
            out.extend(str(v) for v in list(value)[:n])
        else:
            out.extend([str(value)] * n)
    return np.asarray(out, dtype=str)


def write_pass(
    path: Path,
    *,
    feats: list[torch.Tensor],
    fracs: list[torch.Tensor],
    calls: list[int],
    ids: list[dict[str, Any]],
    scalars: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Write the npz and return ``(features, R, identifier columns)`` for the projector."""
    features = torch.cat(feats).cpu().numpy().astype(np.float32)
    frac = torch.cat(fracs).float().cpu().numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(frac > 0, 1.0 / frac, np.nan).astype(np.float32)
    hook_calls = np.repeat(np.asarray(calls, np.int64), [e["n"] for e in ids])
    columns = {key: identifier_column(ids, key) for key in IDENTIFIER_KEYS}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        features=features,
        R=r,
        hook_calls=hook_calls,
        **{k: np.asarray(v) for k, v in scalars.items()},
        **columns,
    )
    return features, r, columns
