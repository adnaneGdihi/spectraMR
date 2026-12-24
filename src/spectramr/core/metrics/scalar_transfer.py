"""One device->host sync for a batch of scalar tensors.

Three sites had independently grown the same fused-transfer idiom
(``torch.stack(...).cpu().tolist()``) because the naive spelling -- ``.item()``
per entry -- costs one GPU sync *each*. A sync is not merely slow: it drains the
queue, so N syncs in a loop also destroy the overlap between one metric's kernels
and the next one's launch.

This module owns the mechanism and nothing else. **Reduction policy stays with
the caller**, deliberately: ``mean()`` over a non-scalar is the right answer for a
per-sample loss and a *defect* for a metric that is supposed to return a scalar.
Folding both into one helper is how two different questions end up sharing one
answer (pitfall #13b), so :func:`fuse_to_host` refuses anything but scalars and
lets each caller reduce first.

Lives in ``core/`` because ``core.metrics.computer`` is its main consumer and
``core`` may not import from ``infrastructure`` (non-negotiable #5) -- the
pre-existing copy of this idiom sits in a strategy mixin, which the computer
cannot reach.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from spectramr.core.metrics.outcome import NotApplicableSample

__all__ = ["HostScalars", "fuse_to_host", "host_scalars"]


def fuse_to_host(scalars: Sequence[torch.Tensor]) -> list[float]:
    """Transfer already-scalar tensors to the host in a SINGLE sync.

    Args:
        scalars: Single-element, real-valued tensors, in the order the caller
            wants them back.

    Returns:
        One Python float per input, in input order. Empty in, empty out.

    Raises:
        ValueError: If any entry is not a single-element tensor, or is complex.
            Both are caller-policy questions (how to reduce, which part to take)
            and guessing here would silently answer them.

    Note:
        Values are widened to ``float64`` before stacking so a mixed fp16/fp32
        batch under AMP has a uniform dtype. Widening is lossless, so this is
        not a precision change -- it is the reason a naive ``torch.stack`` of
        autocast outputs raises.
    """
    if not scalars:
        return []

    prepared: list[torch.Tensor] = []
    for i, t in enumerate(scalars):
        if not isinstance(t, torch.Tensor):
            raise ValueError(
                f"fuse_to_host[{i}]: expected a torch.Tensor, got "
                f"{type(t).__name__}. Convert non-tensors before calling."
            )
        if t.numel() != 1:
            raise ValueError(
                f"fuse_to_host[{i}]: expected a single-element tensor, got "
                f"shape {tuple(t.shape)}. Reduce it first -- mean() is correct "
                "for a loss and wrong for a metric, so this helper will not pick."
            )
        if torch.is_complex(t):
            raise ValueError(
                f"fuse_to_host[{i}]: complex tensor. Take .real or .abs() first; "
                "which one is meaningful depends on the quantity."
            )
        prepared.append(t.detach().reshape(()).double())

    try:
        # THE point of this module: one sync for the whole batch.
        return [float(v) for v in torch.stack(prepared).cpu().tolist()]
    except RuntimeError:
        # Entries on different devices defeat the stack. Correctness outranks
        # the fusion, so fall back to per-tensor transfers rather than raising.
        return [float(t.cpu().item()) for t in prepared]


@dataclass(frozen=True)
class HostScalars:
    """A validation metric dict split into host floats and declared N/A samples.

    Attributes:
        values: Every real scalar, as a Python float, in input order.
        not_applicable: Values that are a :class:`NotApplicableSample`: not a
            measurement and not an error, so they are kept out of ``values``.
        order: Every input key, in input order.
    """

    values: dict[str, float]
    not_applicable: dict[str, NotApplicableSample]
    order: tuple[str, ...]

    def as_row(self) -> dict[str, float]:
        """One float per key: the scalars, with each N/A sample written as NaN.

        A table keeps its column for a metric that is N/A on every row.
        """
        return {k: self.values.get(k, math.nan) for k in self.order}


def _is_real_numpy(value: np.ndarray | np.generic) -> bool:
    return bool(
        np.issubdtype(value.dtype, np.integer) or np.issubdtype(value.dtype, np.floating)
    )


def host_scalars(metrics: Mapping[str, Any] | None) -> HostScalars:
    """Convert a validation metric dict to host floats, with one transfer for all tensors.

    Rules, by value type:

    * ``int``, ``float``, a real numpy scalar or one-element real array: a float.
    * A one-element real tensor on any device: a float. All such tensors cross to
      the host together through :func:`fuse_to_host`, so a call makes at most one
      transfer (none when the dict holds no tensor).
    * :class:`NotApplicableSample`: kept out of ``values`` and listed in
      ``not_applicable``.
    * ``bool`` (Python, numpy or a bool tensor): ``TypeError``. A flag is not a
      metric, and converting it to 0/1 would put it in a metric column.
    * Anything else (``str``, ``None``, a multi-element or complex tensor or
      array, a container): ``TypeError``. No validation step returns one today;
      reducing or dropping it here would hide the producer's defect.

    Raises:
        TypeError: Naming the key and the value's type.
    """
    order: list[str] = []
    values: dict[str, float] = {}
    not_applicable: dict[str, NotApplicableSample] = {}
    tensors: dict[str, torch.Tensor] = {}
    for raw_key, value in (metrics or {}).items():
        key = str(raw_key)
        order.append(key)
        if isinstance(value, NotApplicableSample):
            not_applicable[key] = value
        elif isinstance(value, (bool, np.bool_)) or (
            isinstance(value, torch.Tensor) and value.dtype == torch.bool
        ):
            raise TypeError(
                f"validation metric {key!r} is a bool; a flag is not a metric. "
                "Return it as 1.0/0.0 if it is meant to be a column."
            )
        elif isinstance(value, torch.Tensor):
            if value.numel() != 1 or value.is_complex():
                raise TypeError(
                    f"validation metric {key!r} is a tensor of shape {tuple(value.shape)} "
                    f"and dtype {value.dtype}; only one-element real tensors are metrics. "
                    "Reduce it in the strategy."
                )
            tensors[key] = value
        elif isinstance(value, (int, float)) or (
            isinstance(value, np.generic) and _is_real_numpy(value)
        ):
            values[key] = float(value)
        elif isinstance(value, np.ndarray) and value.size == 1 and _is_real_numpy(value):
            values[key] = float(value.reshape(()))
        else:
            raise TypeError(
                f"validation metric {key!r} is a {type(value).__name__}, not a real scalar."
            )
    if tensors:
        values.update(zip(tensors, fuse_to_host(list(tensors.values())), strict=True))
    return HostScalars(
        values={k: values[k] for k in order if k in values},
        not_applicable=not_applicable,
        order=tuple(order),
    )
