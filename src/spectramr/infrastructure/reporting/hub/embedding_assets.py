"""Run-page data for ``analysis/embeddings/*.npz``: a 2-D PCA of each pass, computed here.

Each pass is projected on its own principal axes (numpy SVD on at most ``max_rows`` rows),
so two passes' scatters share no axes; the panel compares structure, not coordinates.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

__all__ = ["embeddings", "pca_2d"]

_NAME = re.compile(r"^(?P<split>[a-z]+)_iter(?P<it>\d+)\.npz$")
_COLOUR_KEYS = ("contrast", "subject_id")


def pca_2d(features: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Rows projected on the first two principal axes, and their explained-variance shares."""
    x = np.asarray(features, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    k = min(2, vt.shape[0])
    proj = x @ vt[:k].T
    if k < 2:
        proj = np.pad(proj, ((0, 0), (0, 2 - k)))
    total = float((s**2).sum())
    share = [float(v**2 / total) if total > 0 else 0.0 for v in s[:2]]
    return proj, share + [0.0] * (2 - len(share))


def _pass(path: Path, max_rows: int) -> dict | None:
    try:
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    except (OSError, ValueError) as exc:
        logger.warning("unreadable %s (%s)", path, exc)
        return None
    feats = data.get("features")
    if feats is None or feats.ndim != 2 or len(feats) < 2:
        return None
    n = min(len(feats), max_rows)
    proj, share = pca_2d(feats[:n])
    # Colour by contrast where the loader named one, else by subject.
    colour_key = next(
        (k for k in _COLOUR_KEYS if k in data and any(str(v) for v in data[k][:n])), None
    )
    labels = [str(v) or "?" for v in data[colour_key][:n]] if colour_key else ["all"] * n
    r = data.get("R")
    return {
        "x": np.round(proj[:, 0], 5).tolist(),
        "y": np.round(proj[:, 1], 5).tolist(),
        "share": [round(v, 4) for v in share],
        "colour_by": colour_key or "none",
        "labels": labels,
        "R": [None if not np.isfinite(v) else round(float(v), 3) for v in r[:n]]
        if r is not None
        else None,
        "module_path": str(data.get("module_path", "")),
        "pooling": str(data.get("pooling", "")),
        "n": n,
    }


def embeddings(run: Path, max_rows: int = 2048, last_val: int = 4) -> dict | None:
    """``{"<split> @ <iteration>": pass}`` for the ``last_val`` latest val passes and every
    test pass, latest last; None without. Bounded because every pass is inlined in the page."""
    d = run / "analysis" / "embeddings"
    found = []
    for path in d.glob("*.npz") if d.is_dir() else ():
        m = _NAME.match(path.name)
        if m:
            found.append((m["split"] != "test", int(m["it"]), m["split"], path))
    out: dict = {}
    # Validation passes in step order, the test pass last.
    ordered = sorted(found, key=lambda t: (not t[0], t[1]))
    val = [f for f in ordered if f[0]]
    keep = val[-last_val:] + [f for f in ordered if not f[0]]
    for _, it, split, path in keep:
        entry = _pass(path, max_rows)
        if entry is not None:
            out[f"{split} @ {it}"] = entry
    return out or None
