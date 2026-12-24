"""Per-layer singular-value spectra of a run's checkpoint: stable rank and power-law exponent.

Each weight tensor is read whole from the safetensors checkpoint (no model is built) and
viewed as a matrix, ``[out, in * k * k]`` for a convolution; a complex layer's
``weight_real`` / ``weight_imag`` pair is read as one complex matrix. Two summaries per layer:

- **stable rank** ``||W||_F^2 / sigma_max^2``: how many directions the layer effectively uses.
- **alpha**, the power-law exponent of the tail of the eigenvalues ``lambda = sigma^2``, from
  the Hill estimator over the top 10 % (at least 5). The heavy-tailed self-regularisation
  reading (Martin and Mahoney, 2021) takes 2 <= alpha <= 6 as typical of a trained layer,
  below 2 as over-fitted, above 6 as under-trained: a heuristic, not a test.

Matrices with fewer than ``MIN_DIM`` rows or columns, or more than ``MAX_ELEMENTS`` entries,
are skipped and named, so the SVD cost of one figure stays bounded.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .weights import _FLOAT_DTYPES, _MODEL_PREFIX, HAVE_SAFETENSORS

MIN_DIM = 8
MAX_ELEMENTS = 4_000_000
MAX_LAYERS = 160


@dataclass(frozen=True)
class LayerSpectrum:
    name: str
    shape: tuple[int, ...]
    stable_rank: float
    alpha: float
    sigma_max: float


def hill_alpha(eigenvalues: np.ndarray, tail: float = 0.1, min_k: int = 5) -> float:
    """Power-law exponent of the largest ``eigenvalues`` (descending order not required)."""
    lam = np.sort(np.asarray(eigenvalues, dtype=np.float64))[::-1]
    lam = lam[lam > 0]
    k = max(min_k, int(len(lam) * tail))
    if len(lam) <= k:
        return float("nan")
    logs = np.log(lam[:k] / lam[k])
    total = float(logs.sum())
    return 1.0 + k / total if total > 0 else float("nan")


def summarise(matrix: np.ndarray) -> tuple[float, float, float]:
    """``(stable_rank, alpha, sigma_max)`` of one weight matrix."""
    dtype = np.complex128 if np.iscomplexobj(matrix) else np.float64
    sigma = np.linalg.svd(matrix.astype(dtype), compute_uv=False)
    smax = float(sigma[0]) if sigma.size else 0.0
    stable = float((sigma**2).sum() / smax**2) if smax > 0 else float("nan")
    return stable, hill_alpha(sigma**2), smax


def layer_spectra(path: str | Path) -> tuple[list[LayerSpectrum], list[str]]:
    """Spectra of every weight matrix in a checkpoint, and the names skipped for size."""
    if not HAVE_SAFETENSORS:
        raise RuntimeError("safetensors is required to read checkpoints for the weight figures")
    return _spectra(str(path))


@functools.lru_cache(maxsize=32)
def _spectra(path: str) -> tuple[list[LayerSpectrum], list[str]]:
    from spectramr.infrastructure.checkpointing.codecs.safetensors_codec import (
        open_checkpoint_tensors,
    )

    out: list[LayerSpectrum] = []
    skipped: list[str] = []
    with open_checkpoint_tensors(path) as handle:
        keys = []
        for key in handle.keys():  # noqa: SIM118 - the handle is not iterable
            _, _, param = key.partition(":")
            sl = handle.get_slice(key)
            if param.startswith(_MODEL_PREFIX) and sl.get_dtype() in _FLOAT_DTYPES:
                keys.append((param[len(_MODEL_PREFIX) :], key, tuple(sl.get_shape())))
        by_name = {name: (key, shape) for name, key, shape in keys}
        for name, key, shape in sorted(keys):
            # Complex layers store W = W_real + i W_imag as two tensors; read them as one.
            if name.endswith("weight_imag"):
                continue
            imag = by_name.get(name[: -len("_real")] + "_imag") if name.endswith("_real") else None
            if len(shape) < 2 or not (name.endswith("weight") or imag is not None):
                continue
            rows, cols = shape[0], math.prod(shape[1:])
            if min(rows, cols) < MIN_DIM or rows * cols > MAX_ELEMENTS or len(out) >= MAX_LAYERS:
                skipped.append(name)
                continue
            matrix = handle.get_tensor(key).float().reshape(rows, cols).numpy()
            if imag is not None:
                matrix = (
                    matrix + 1j * handle.get_tensor(imag[0]).float().reshape(rows, cols).numpy()
                )
                name = name[: -len("_real")]
            stable, alpha, smax = summarise(matrix)
            out.append(LayerSpectrum(name, shape, stable, alpha, smax))
    return out, skipped
