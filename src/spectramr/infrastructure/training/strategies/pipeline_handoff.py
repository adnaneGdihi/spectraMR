"""The hand-off of a chain of stages, one owner for ``training.multi`` and ``infer --chain``."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import torch

__all__ = ["hand_off"]


def hand_off(
    x: torch.Tensor,
    names: Iterable[str],
    forward: Callable[[str, torch.Tensor], torch.Tensor],
    passed_on: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Run the stages ``names`` in order, the output of one the input of the next.

    ``passed_on(name, output)`` is what the next stage receives of an output (the output itself by
    default). Returns the last value passed on and each stage's own output.
    """
    outputs: dict[str, torch.Tensor] = {}
    for name in names:
        outputs[name] = forward(name, x)
        x = outputs[name] if passed_on is None else passed_on(name, outputs[name])
    return x, outputs
