"""Zero-dimensional parameters under FSDP2, which shards along dimension 0 and refuses them.

They are given one dimension before the shard, which broadcasts as the scalar did, and get their own
shape back in every state a checkpoint holds, so a file fits the unsharded model.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

__all__ = [
    "lift_scalars",
    "lifted_optimizer_state",
    "lifted_state",
    "lowered_optimizer_state",
    "lowered_state",
]

#: Attribute on the sharded root holding the dotted names of its lifted parameters.
LIFTED_ATTR = "_spectramr_lifted_scalars"
#: The optimizer's own counter, never a moment of the parameter.
_COUNTERS = frozenset({"step"})


def lift_scalars(model: nn.Module) -> tuple[str, ...]:
    """Replace each 0-d parameter of ``model`` by one of shape ``[1]``; a tied one stays tied."""
    lifted: dict[int, nn.Parameter] = {}
    names = []
    for name, param in list(model.named_parameters(remove_duplicate=False)):
        if param.dim():
            continue
        if id(param) not in lifted:
            lifted[id(param)] = nn.Parameter(
                param.detach().reshape(1), requires_grad=param.requires_grad
            )
        owner, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(owner), leaf, lifted[id(param)])
        names.append(name)
    setattr(model, LIFTED_ATTR, tuple(names))
    return tuple(names)


def _names(model: Any) -> tuple[str, ...]:
    return getattr(model, LIFTED_ATTR, ())


def lowered_state(model: Any, state: dict[str, Any]) -> dict[str, Any]:
    """``state`` of the sharded ``model`` with the scalars as the unsharded one holds them."""
    return state | {n: state[n].reshape(()) for n in _names(model) if n in state}


def lifted_state(model: Any, state: dict[str, Any]) -> dict[str, Any]:
    return state | {n: state[n].reshape(1) for n in _names(model) if n in state}


def _reshaped_moments(model: Any, state: dict[str, Any], shape: tuple[int, ...]) -> dict[str, Any]:
    if not state or not _names(model):
        return state
    moments = dict(state["state"])
    for name in _names(model):
        if name in moments:
            moments[name] = {
                k: v.reshape(shape) if torch.is_tensor(v) and k not in _COUNTERS else v
                for k, v in moments[name].items()
            }
    return {**state, "state": moments}


def lowered_optimizer_state(model: Any, state: dict[str, Any]) -> dict[str, Any]:
    """:func:`lowered_state` of a full optimizer state dict, keyed by parameter name."""
    return _reshaped_moments(model, state, ())


def lifted_optimizer_state(model: Any, state: dict[str, Any]) -> dict[str, Any]:
    return _reshaped_moments(model, state, (1,))
