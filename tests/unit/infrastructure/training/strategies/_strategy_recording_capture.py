"""What one training step did to every optimizer and network, and the RNG it leaves alone."""

from __future__ import annotations

import contextlib
import random
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn.parameter import UninitializedParameter
from torch.optim.optimizer import register_optimizer_step_pre_hook

from tests.fixtures.golden_compare import tensor_digest

Owners = dict[str, list[nn.Parameter]]


@contextlib.contextmanager
def preserved_rng() -> Iterator[None]:
    """Put the python, numpy and torch generators back as they were."""
    python, numpy, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_rng_state(torch_state)


@contextlib.contextmanager
def one_thread() -> Iterator[None]:
    """One CPU thread: a split sum rounds differently for every thread count."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def owners(strategy: Any, models: dict[str, nn.Module]) -> Owners:
    """The parameters of every optimizer the strategy holds, and of the stand-in networks."""
    optimizers = dict(strategy.env.optimizers)
    optimizers.update(
        {k: v for k, v in vars(strategy).items() if isinstance(v, torch.optim.Optimizer)}
    )
    found = {
        name: [p for g in opt.param_groups for p in g["params"]] for name, opt in optimizers.items()
    }
    found.update({f"model.{k}": list(m.parameters()) for k, m in models.items()})
    # A lazy module's parameters have no value until its first forward.
    ready = {
        k: [p for p in v if not isinstance(p, UninitializedParameter)] for k, v in found.items()
    }
    return {k: v for k, v in ready.items() if v}


def _real(t: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(t).reshape(-1) if t.is_complex() else t.reshape(-1)


def _delta_record(deltas: torch.Tensor) -> dict[str, Any]:
    """Size and shape of an update apart, so a tiny one is not inside the compare tolerance."""
    largest = float(deltas.abs().max())
    if largest == 0.0:
        return {"moved": False}
    return {"max_update": largest, "update": tensor_digest(deltas / largest)}


@contextlib.contextmanager
def updates(find: Callable[[], Owners]) -> Iterator[Callable[[], dict[str, Any]]]:
    """Yield the after-minus-before record of each owner's parameters."""
    before = {id(p): p.detach().clone() for ps in find().values() for p in ps}

    def remember(optimizer: torch.optim.Optimizer, *_: Any) -> None:
        # Parameters a strategy creates inside the step are first seen here.
        for group in optimizer.param_groups:
            for p in group["params"]:
                before.setdefault(id(p), p.detach().clone())

    def record() -> dict[str, Any]:
        return {
            name: _delta_record(
                torch.cat([_real(p.detach() - before.get(id(p), p.detach())) for p in ps])
            )
            for name, ps in find().items()
        }

    handle = register_optimizer_step_pre_hook(remember)
    try:
        yield record
    finally:
        handle.remove()
