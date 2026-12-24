"""Bottleneck resolution and pooling for ``logging.diagnostics.embeddings``.

Everything here stays on the device: the capture moves a pass to the host once.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from spectramr.core.module_utils import WRAPPER_ATTRS
from spectramr.data.batch_types import read_batch_field
from spectramr.models.interfaces.bottleneck import (
    BottleneckLayout,
    BottleneckNotDeclaredError,
    ExposesBottleneck,
)

__all__ = ["RowTrack", "acquired_fraction", "declared_bottleneck", "pool_features"]


def _unwrap_uncompiled(model: Any) -> Any:
    """The innermost module; raises on a ``torch.compile`` wrapper at any level."""
    inner = model
    for _ in range(8):
        if getattr(inner, "_orig_mod", None) is not None:
            # A hook on a compiled graph forces recompiles and can be skipped by inductor.
            raise RuntimeError(
                "logging.diagnostics.embeddings refuses a torch.compile'd generator "
                f"({type(inner).__name__}); disable compilation or the embedding capture."
            )
        nxt = next(
            (getattr(inner, a) for a in WRAPPER_ATTRS if getattr(inner, a, None) is not None),
            None,
        )
        if nxt is None or nxt is inner:
            return inner
        inner = nxt
    return inner


def _refuse_compiled_regions(inner: nn.Module) -> None:
    """Regional compile (``compile_regions``) swaps children for ``OptimizedModule`` in place."""
    compiled = [
        name or "<root>"
        for name, m in inner.named_modules()
        if getattr(m, "_orig_mod", None) is not None
    ]
    if compiled:
        raise RuntimeError(
            "logging.diagnostics.embeddings refuses a generator with torch.compile'd regions "
            f"({', '.join(compiled[:5])}); disable compilation or the embedding capture."
        )


def declared_bottleneck(model: Any) -> tuple[nn.Module, str, BottleneckLayout]:
    """``(module, dotted path, layout)`` of the model's declared bottleneck, or raise."""
    inner = _unwrap_uncompiled(model)
    if isinstance(inner, nn.Module):
        _refuse_compiled_regions(inner)
    if not isinstance(inner, ExposesBottleneck):
        raise BottleneckNotDeclaredError(
            f"logging.diagnostics.embeddings is enabled but {type(inner).__name__} does not "
            "implement ExposesBottleneck (models/interfaces/bottleneck.py); declare its "
            "bottleneck or disable the capture."
        )
    module = inner.bottleneck_module()
    layout = inner.bottleneck_layout()
    if layout not in ("real", "interleaved_complex", "complex"):
        raise ValueError(f"{type(inner).__name__} declared an unknown bottleneck layout {layout!r}")
    path = next((name for name, m in inner.named_modules() if m is module), None)
    if path is None:
        raise RuntimeError(
            f"{type(inner).__name__}.bottleneck_module() returned a module that is not one of "
            "its submodules; a hook on it would never fire."
        )
    return module, path or "<root>", layout


def pool_features(x: torch.Tensor, layout: BottleneckLayout) -> torch.Tensor:
    """``[B, F]`` float32: spatial means; complex features add their magnitude mean first.

    A plain mean of complex features cancels by phase, so the magnitude mean leads and the
    real/imaginary means follow (``F = 3C``); real features give ``F = C``.
    """
    x = x.detach()
    dims = tuple(range(2, x.ndim))

    def _mean(t: torch.Tensor) -> torch.Tensor:
        return t.mean(dim=dims) if dims else t

    if layout == "real":
        if x.is_complex():
            raise ValueError("bottleneck declared 'real' but its output is a complex tensor")
        return _mean(x.float())
    if layout == "complex":
        if not x.is_complex():
            raise ValueError("bottleneck declared 'complex' but its output is a real tensor")
        x = x.to(torch.complex64)
        re, im = x.real, x.imag
    else:
        if x.is_complex() or x.ndim < 2 or x.shape[1] % 2:
            raise ValueError(
                "bottleneck declared 'interleaved_complex' but its output is "
                f"{tuple(x.shape)} {x.dtype}; expected a real [B, 2C, ...] tensor"
            )
        x = x.float()
        re, im = x[:, 0::2], x[:, 1::2]
    return torch.cat([_mean(torch.hypot(re, im)), _mean(re), _mean(im)], dim=1)


def acquired_fraction(batch: Any, n: int, device: torch.device) -> torch.Tensor:
    """Per-sample fraction of nonzero mask entries (``R = 1 / fraction``); NaN without a mask.

    A mask whose leading extent is not ``n`` is one shared mask and is averaged whole.
    """
    mask = read_batch_field(batch, "mask", "acceleration_mask")
    if not isinstance(mask, torch.Tensor) or mask.numel() == 0:
        return torch.full((n,), float("nan"), device=device)
    acquired = (mask.detach() != 0).float()
    if acquired.ndim >= 2 and acquired.shape[0] == n:
        return acquired.reshape(n, -1).mean(dim=1).to(device)
    return acquired.mean().expand(n).to(device)


class RowTrack:
    """The rows one selection of bottleneck calls resolves to, pooled on the device.

    Inside a chunked call each chunk contributes its last call (for a reverse sampler,
    that chunk's final step), in order; a later chunked call replaces an earlier one.
    Without one, the last call stands.
    """

    def __init__(self) -> None:
        self.last: torch.Tensor | None = None
        self.chunks: list[torch.Tensor] | None = None
        self.error: str | None = None
        self.entered = False

    @property
    def seen(self) -> bool:
        return self.entered or self.last is not None or self.chunks is not None

    def call(self, pooled: torch.Tensor) -> None:
        self.last = pooled

    def started(self) -> None:
        self.chunks, self.last = [], None

    def finished(self, rows: int) -> None:
        if self.error is not None or self.chunks is None:
            return
        if self.last is None:
            self.error = "a chunk made no bottleneck call"
        elif self.last.shape[0] != rows:
            self.error = (
                f"a chunk of {rows} samples ended on a bottleneck call of "
                f"{self.last.shape[0]} rows: an undeclared batch fold (coils, guidance)"
            )
        else:
            self.chunks.append(self.last)
        self.last = None

    def rows(self) -> torch.Tensor | None:
        return torch.cat(self.chunks) if self.chunks else self.last
