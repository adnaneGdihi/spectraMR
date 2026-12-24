"""Two D+G steps of an unpaired GAN strategy, for comparing two ways of running them."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch


def run_two_steps(
    strat: Any,
    batch_fn: Callable[[], dict],
    gens: Sequence[torch.nn.Module],
    nets: Sequence[torch.nn.Module],
) -> tuple[list[torch.Tensor], list[torch.Tensor], int]:
    """The losses, the final weights of ``nets``, and the full passes ``gens`` ran."""
    passes: list[int] = []
    for gen in gens:
        gen.register_forward_hook(lambda *_a: passes.append(1))
    torch.manual_seed(1)
    batch, losses = batch_fn(), []
    for step in (1, 2):
        for cfg in strat.train_step(batch, epoch=0, iteration=step):
            cfg["optimizer"].zero_grad(set_to_none=True)
            loss = cfg["closure"]()
            loss.backward()
            cfg["optimizer"].step()
            losses.append(loss.detach())
    return losses, [p.detach().clone() for net in nets for p in net.parameters()], len(passes)
