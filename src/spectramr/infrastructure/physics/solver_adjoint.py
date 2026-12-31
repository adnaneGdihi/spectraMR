r"""The gradient of a library solver, from one more solve of the same system.

A solver of :math:`x = \arg\min \tfrac12\|Ax-y\|^2 + \tfrac{\mu}{2}\|x-r\|^2` returns an image
that is affine in the reference :math:`r`, the network's image. With :math:`N = A^HA + \mu I`:

* **image**: :math:`g = \mu N^{-1} v` for a loss gradient :math:`v`. Because :math:`x` is affine in
  :math:`r`, :math:`g = (x(r + a v) - x(r)) / a` holds for every :math:`a`, so one more solve of the
  same system gives it, on any operator, without that operator being known here.
* **mu**: :math:`\partial L / \partial \log\mu = \mathrm{Re}\langle g, r - x\rangle`. The logarithm
  removes the factor between a relative and an absolute weight.
* **k-space**: :math:`W A g / \mu`, :math:`W` the weights, for the Cartesian SENSE operator of ``fft_ops``.

The backward pass is that of the converged problem. A solve cut off early has a wrong gradient,
:func:`truncation_error`; the measured errors are in ``docs/solver_layer.rst``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from spectramr_io import solvers
from torch.autograd.function import once_differentiable

from spectramr.core.fp32_precision import autocast_off
from spectramr.infrastructure.physics.fft_ops import sense_forward

__all__ = ["Problem", "Solve", "truncation_error"]

_LIBRARY_LOG = logging.getLogger("spectramr_io.solvers.quality")

#: The size of ``a v`` against the images of the item. Large, so the backward solve stops on ``v``
#: and not on the data; the rounding error of the difference stays that of ``v``.
_STEP = 100.0


@dataclass(frozen=True)
class Problem:
    """What one solve is given beside its tensors."""

    method: str
    params: Mapping[str, Any]
    #: Whether the method can start from an image; the reference is then the start.
    starts: bool
    map_sets: bool
    names: tuple[str, ...]
    #: The library's warnings this layer has let through.
    said: set[tuple[Any, ...]]
    #: Filled by the solve: the per-item numbers of the forward pass.
    info: dict[str, Any] = field(default_factory=dict)

    def solve(
        self,
        kspace: torch.Tensor,
        image: torch.Tensor | None,
        mask: torch.Tensor | None,
        maps: torch.Tensor | None,
        arrays: tuple[torch.Tensor, ...],
    ) -> Any:
        given: dict[str, Any] = {} if image is None else {"x_ref": image}
        if self.starts and image is not None:
            given["x_init"] = image
        named = dict(zip(self.names, arrays, strict=True))
        if "weights" in named:
            given["weights"] = named.pop("weights")
        with _said_once(self.said):
            return solvers.solve(
                self.method,
                kspace,
                mask=mask,
                maps=maps,
                arrays=named or None,
                map_sets=self.map_sets,
                **given,
                **self.params,
            )


class Solve(torch.autograd.Function):
    """The solve, with the gradient of the converged problem."""

    @staticmethod
    def forward(ctx, problem, log_mu, image, kspace, mask, maps, *arrays):
        given = [None if t is None else t.detach() for t in (image, kspace, mask, maps, *arrays)]
        image, kspace, mask, maps, *arrays = given
        result = problem.solve(kspace, image, mask, maps, tuple(arrays))
        ctx.problem = problem
        problem.info.update(result.info)
        weight = result.info["lambda_absolute"] if ctx.needs_input_grad[3] else None
        ctx.save_for_backward(result.image, weight, image, kspace, mask, maps, *arrays)
        return result.image

    @staticmethod
    @once_differentiable
    def backward(ctx, v):
        x, weight, image, kspace, mask, maps, *arrays = ctx.saved_tensors
        problem = ctx.problem
        origin = torch.zeros_like(x) if image is None else image
        item = (-3, -2, -1) if problem.map_sets else (-2, -1)
        size = _norm(v, item)
        scale = _STEP * (_norm(x, item) + _norm(origin, item)) / size
        # An item with a zero gradient, or no signal, has none; one that overflowed under a loss
        # scaler must reach the scaler as NaN and not stop the solve.
        usable = torch.isfinite(scale) & (scale > 0)
        scale = torch.where(usable, scale, 1.0)
        moved = origin + torch.where(usable, v * scale, 0.0).to(x.dtype)
        with autocast_off(v):
            ahead = problem.solve(kspace, moved, mask, maps, tuple(arrays)).image
        g = ((ahead - x) / scale).to(x.dtype)
        g = torch.where(torch.isfinite(size), g, torch.nan)

        grads: list[torch.Tensor | None] = [None] * (6 + len(arrays))
        if ctx.needs_input_grad[1]:
            grads[1] = (g.conj() * (origin - x)).real.sum(dtype=torch.float64).float().reshape(1)
        if ctx.needs_input_grad[2]:
            grads[2] = g
        if ctx.needs_input_grad[3]:
            grads[3] = _sampled(g / weight[..., None, None], kspace, mask, maps)
            if "weights" in problem.names:
                weights = arrays[problem.names.index("weights")]
                grads[3] = grads[3] * _plane(weights, kspace)
        return tuple(grads)


@contextmanager
def _said_once(said: set[tuple[Any, ...]]) -> Generator[None]:
    """Let each kind of quality warning of the library through once: it measures every call, and a
    training step makes two calls per stage."""

    def new(record: logging.LogRecord) -> bool:
        kind = (record.msg, *record.args[:2]) if isinstance(record.args, tuple) else (record.msg,)
        known = kind in said
        said.add(kind)
        return not known

    _LIBRARY_LOG.addFilter(new)
    try:
        yield
    finally:
        _LIBRARY_LOG.removeFilter(new)


def _norm(t: torch.Tensor, dims: tuple[int, ...]) -> torch.Tensor:
    # float64: a loss gradient's squares underflow float32.
    return torch.linalg.vector_norm(t, dim=dims, keepdim=True, dtype=torch.complex128)


def _plane(t: torch.Tensor, kspace: torch.Tensor) -> torch.Tensor:
    """A mask or weights with the coil dim of ``kspace``, of size 1."""
    return t if t.dim() == kspace.dim() else t.unsqueeze(-3)


def _sampled(
    image: torch.Tensor, kspace: torch.Tensor, mask: torch.Tensor, maps: torch.Tensor
) -> torch.Tensor:
    """``A image`` on the shape of ``kspace``, by spectraMR's own SENSE operator."""
    lead, plane = kspace.shape[:-3], kspace.shape[-2:]
    coils = maps.expand(*lead, *kspace.shape[-3:]).reshape(-1, *kspace.shape[-3:])
    mask = _plane(mask, kspace).to(torch.float32).expand(*lead, 1, *plane).reshape(-1, 1, *plane)
    out = sense_forward(image.to(torch.complex64).reshape(-1, 1, *plane), coils, mask)
    return out.reshape(kspace.shape)


def truncation_error(mu: float, params: Mapping[str, Any], sweeps: bool = False) -> float:
    r"""How wrong the gradient may be, relatively, after the ``max_iter`` iterations of ``params``.

    Krylov and Chebyshev methods: :math:`2\rho^K` with :math:`\rho = (\sqrt\kappa-1)/(\sqrt\kappa+1)`
    and :math:`\kappa = (1+\mu)/\mu`, ``mu`` relative to the bound of :math:`\|A\|^2`. ``sweeps``,
    for Kaczmarz: :math:`e^{-w K \mu/(1+\mu)}`, the rate of one block at relaxation :math:`w`.
    """
    iterations = params["max_iter"]
    if sweeps:
        w = params.get("relaxation", 1.0)
        return math.exp(-min(w, 2.0 - w) * iterations * mu / (1.0 + mu))
    root = math.sqrt((1.0 + mu) / mu)
    return min(1.0, 2.0 * ((root - 1.0) / (root + 1.0)) ** iterations)
