"""``torch.quantile`` that survives tensors above torch's hard element cap.

``torch.quantile`` raises once the reduced dimension exceeds **2**24** elements
(~16.7M). That is not a theoretical bound for this codebase: a single 3-D
multi-coil volume reaches it, and the call sites that hit it are robust-scale
computations on whole volumes — the ones that decide what intensity the model
sees.

Hoisted here rather than copied a third time. The implementation already
existed in ``infrastructure/physics/digital_twin_simulator.py``; the data layer
had five raw ``torch.quantile`` calls with no guard at all, and
``core/metrics/tissue_segmentation.py`` carried a second, stricter variant.
``core/`` is the shared home every layer may import inward from — the data layer
must not reach into ``infrastructure/`` (non-negotiable #5).

Two separate concerns live here.

**Above the cap** — decimation is a deterministic even stride, never
``randperm``: the quantiles these callers need are statistically unchanged under
uniform subsampling, and a random draw here would perturb
``initialize_accelerator`` seeding and break run-to-run reproducibility.

**Below the cap** — a tensor with no autograd graph goes to ``spectramr_io``'s percentile on
its own device (CPU or CUDA); a graph, a traced transform or a dtype the library does not take
stays on ``torch.quantile``. The library is handed ``q`` as torch rounds it (to the input
dtype), so both read the same two order statistics; only the last bit of the interpolation
between them can differ.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch

from spectramr.core.library_route import library_serves

#: torch.quantile's hard cap on the reduced dimension.
QUANTILE_MAX_ELEMS = 1 << 24

__all__ = ["QUANTILE_MAX_ELEMS", "robust_quantile"]


@functools.cache
def _torch_ranks_in_float64() -> bool | None:
    """Whether this torch evaluates the quantile rank in float64 rather than the input dtype.

    Both round ``q`` to the input dtype first. torch <= 2.13 ranks in the input dtype; 2.14
    ranks in float64 (``Sorting.cpp``: ``q.to(rank_dtype)``). A step at index 9900 of 10,000
    reads the interpolation weight directly: 0.009765625 under a float32 rank. ``None`` when
    neither rule reproduces this torch, so the fast path declines.
    """
    x = (torch.arange(10_000) >= 9_900).to(torch.float32)
    got = torch.quantile(x, 0.99)
    q = torch.tensor(0.99, dtype=torch.float32)
    for rank_dtype in (torch.float32, torch.float64):
        pos = q.to(rank_dtype) * (x.numel() - 1)
        if bool(got == (pos - pos.floor()).to(torch.float32)):
            return rank_dtype == torch.float64
    return None


def _torch_ranks_in_input_dtype() -> bool:
    """The rule ``spectramr_io`` is told (``True``: input dtype); an unknown torch reads as float64."""
    return _torch_ranks_in_float64() is False


def robust_quantile(
    x: torch.Tensor,
    q: float | Sequence[float],
    dim: int | None = None,
    *,
    max_elems: int = QUANTILE_MAX_ELEMS,
) -> torch.Tensor:
    """``torch.quantile`` without its element cap, served by ``spectramr_io`` where possible.

    Above the cap decimation is the only alternative to torch raising. ``dim`` stays on torch:
    the library flattens its input, and a loop over the other axes would be slower.

    Args:
        x: Input tensor.
        q: Quantile in ``[0, 1]``, or a host sequence of them (one sort answers all).
        dim: Reduction dimension; ``None`` flattens.
        max_elems: Decimation threshold. Defaults to torch's own cap.

    Returns:
        The quantile(s) in ``x``'s dtype and device, same shape semantics as ``torch.quantile``.
    """
    many = isinstance(q, Sequence)
    qs = tuple(q) if isinstance(q, Sequence) else (q,)

    def torch_q(t: torch.Tensor) -> torch.Tensor | float:
        return torch.tensor(qs, dtype=t.dtype, device=t.device) if many else qs[0]

    if dim is None:
        flat = x.reshape(-1)
        n = flat.numel()
        if n > max_elems:
            step = (n + max_elems - 1) // max_elems
            flat = flat[::step]
        in_range = bool(qs) and all(0.0 <= v <= 1.0 for v in qs)
        if not (in_range and library_serves(flat, "select:percentile")):
            return torch.quantile(flat, torch_q(flat))
        # Imported here: native_extension imports this module before it can report a missing wheel.
        from spectramr_io import percentile

        rounded = torch.tensor(qs, dtype=flat.dtype).tolist()
        out = percentile(flat.detach(), tuple(100.0 * v for v in rounded)).to(flat.dtype)
        return out if many else out[0]

    n = x.shape[dim]
    if n > max_elems:
        step = (n + max_elems - 1) // max_elems
        idx = torch.arange(0, n, step, device=x.device)
        x = x.index_select(dim, idx)
    return torch.quantile(x, torch_q(x), dim=dim)
