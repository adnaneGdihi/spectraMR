"""The conflict detector: a targeted tensor its module evidently set on purpose is refused.

A weight is refused when it is a single element, constant, constant along every axis but
one channel axis (dim 0, or dim 1 for a transposed conv), or an exact scaled identity
(``eye_``) or centre-tap identity (``dirac_``). A bias is refused when it is a non-zero
constant or leaves the default ``|b| <= 1/sqrt(fan_in)`` support. A deliberate non-constant
weight inside that support (a trainable fixed filter, say) is invisible here; such a module
must be marked.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from spectramr.config.schemas.initialization import InitializationConfigSchema

    from .planning import Planned

__all__ = ["InitializationConflict", "refuse_conflicts", "weight_conflict"]


class InitializationConflict(ValueError):  # noqa: N818  # a conflict, not a generic error
    """A targeted parameter was set deliberately by its module and is not declared."""


def _is_constant(t: Tensor) -> bool:
    flat = t.reshape(-1)
    return flat.numel() > 0 and bool((flat == flat[0]).all())


def _channel_constant(t: Tensor, axis: int) -> bool:
    """Constant along every axis but ``axis``, where each slice has more than one element."""
    rows = t.movedim(axis, 0).reshape(t.shape[axis], -1)
    return rows.shape[1] > 1 and bool((rows == rows[:, :1]).all())


def _is_identity(t: Tensor) -> bool:
    """``c * eye`` for a 2-D weight, ``c * dirac`` (plain or depthwise) for a conv weight."""
    if t.ndim == 2:
        refs = [torch.eye(*t.shape, dtype=t.dtype, device=t.device)]
    elif 3 <= t.ndim <= 5:
        refs = []
        for groups in {1, t.shape[0]}:
            ref = torch.zeros_like(t)
            nn.init.dirac_(ref, groups=groups)
            refs.append(ref)
    else:
        return False
    for ref in refs:
        support = ref != 0
        c = t[support][:1]
        if c.numel() and bool(c[0] != 0) and torch.equal(t, ref * c[0]):
            return True
    return False


def weight_conflict(t: Tensor) -> str | None:
    """Why ``t`` reads as a deliberate initialisation, or ``None``."""
    t = t.detach()
    if t.numel() == 1:
        return "one-element weight"
    if _is_constant(t):
        return "constant weight"
    if t.ndim >= 2 and (_channel_constant(t, 0) or _channel_constant(t, 1)):
        return "per-channel constant weight"
    if _is_identity(t):
        return "identity/dirac weight"
    return None


def _named(module: nn.Module, params: tuple[nn.Parameter, ...]) -> list[tuple[str, nn.Parameter]]:
    ids = {id(p) for p in params}
    return [(n, p) for n, p in module._parameters.items() if p is not None and id(p) in ids]


def refuse_conflicts(plan: list[Planned], config: InitializationConfigSchema) -> None:
    """Raise :class:`InitializationConflict` naming every undeclared deliberate tensor."""
    findings: list[str] = []
    for item in plan:
        for attr, param in _named(item.module, item.weights):
            why = weight_conflict(param)
            if why is not None:
                findings.append(f"{item.qualname}.{attr}".lstrip(".") + f" ({why})")
        if config.bias != "zeros" or not item.biases:
            continue
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(
            item.module._parameters[item.target.weights[0]]
        )
        bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
        for attr, bias in _named(item.module, item.biases):
            b = bias.detach()
            if (_is_constant(b) and b.numel() > 1 and bool(b.reshape(-1)[0] != 0)) or bool(
                (b.abs() > bound * (1.0 + 1e-6)).any()
            ):
                findings.append(
                    f"{item.qualname}.{attr}".lstrip(".") + " (bias off the default support)"
                )
    if findings:
        raise InitializationConflict(
            "these parameters were set deliberately by their module and are not declared: "
            f"{findings}. Declare each with mark_init_protected(module, reason=...) at the line "
            "that sets it, or set model.initialization.scheme: default."
        )
