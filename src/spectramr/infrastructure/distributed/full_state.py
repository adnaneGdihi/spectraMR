"""The full state of a sharded module and of its optimizer: gathered for a file, scattered from one.

Every checkpoint path under FSDP2 or a pipeline split goes through these four functions, so the 0-d
parameters a shard holds with shape ``[1]`` always have their own shape in the file. All of them are
collectives over the module's mesh.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.distributed.fsdp_scalars import (
    lifted_optimizer_state,
    lifted_state,
    lowered_optimizer_state,
    lowered_state,
)

__all__ = [
    "gather_model_state",
    "gather_optimizer_state",
    "scatter_model_state",
    "scatter_optimizer_state",
]


def _options(**extra: Any) -> Any:
    from torch.distributed.checkpoint.state_dict import StateDictOptions

    return StateDictOptions(full_state_dict=True, **extra)


def gather_model_state(module: Any, *, first_rank_only: bool) -> dict[str, Any]:
    """The whole state of ``module``; ``first_rank_only``: on the CPU of rank 0, ``{}`` elsewhere."""
    from torch.distributed.checkpoint.state_dict import get_model_state_dict

    options = _options(cpu_offload=first_rank_only)
    return lowered_state(module, get_model_state_dict(module, options=options))


def gather_optimizer_state(module: Any, optimizer: Any, *, first_rank_only: bool) -> dict[str, Any]:
    """The whole state of ``optimizer``, keyed by the parameter names of ``module``."""
    from torch.distributed.checkpoint.state_dict import get_optimizer_state_dict

    options = _options(cpu_offload=first_rank_only)
    state = get_optimizer_state_dict(module, optimizer, options=options)
    return lowered_optimizer_state(module, state)


def scatter_model_state(module: Any, state: dict[str, Any], *, strict: bool = True) -> Any:
    """Load the whole ``state``, which every rank holds."""
    from torch.distributed.checkpoint.state_dict import set_model_state_dict

    return set_model_state_dict(
        module, lifted_state(module, state), options=_options(strict=strict)
    )


def scatter_optimizer_state(module: Any, optimizer: Any, state: dict[str, Any]) -> None:
    """Load the whole ``state``, which every rank holds.

    Raises:
        ValueError: One of the file and the run holds moments, the other none.
    """
    from torch.distributed.checkpoint.state_dict import set_optimizer_state_dict

    trains = any(p.requires_grad for group in optimizer.param_groups for p in group["params"])
    if state["state"] and not trains:
        raise ValueError(
            "the checkpoint holds optimizer moments, but no parameter of this run's optimizer "
            "trains: the two runs freeze different weights"
        )
    if state["state"]:
        lifted = lifted_optimizer_state(module, state)
        set_optimizer_state_dict(module, optimizer, lifted, options=_options())
        return
    # torch refuses an empty state, which frozen weights and an SGD without momentum both have.
    if trains and gather_optimizer_state(module, optimizer, first_rank_only=False)["state"]:
        raise ValueError(
            "the checkpoint holds no optimizer moments, but this run's optimizer keeps some: the "
            "two runs freeze different weights or use different optimizers"
        )
    for live, saved in zip(optimizer.param_groups, state["param_groups"], strict=True):
        live.update({k: v for k, v in saved.items() if k != "params"})
