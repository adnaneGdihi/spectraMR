"""Strategy-owned modules and their checkpointed state; bound into ``BaseTrainingStrategy``."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from spectramr.infrastructure.training.strategies.rng_streams import (
    generator_states,
    restore_generator_states,
)

logger = logging.getLogger(__name__)


def _env_owned_param_ids(self) -> set[int]:
    """``id()`` of every parameter owned by the environment (generator /
    discriminator / loss modules). Owned state is anything NOT in this set —
    so a freshly-built strategy module is captured while a module that merely
    aliases the generator is excluded. ``isinstance`` guards keep it safe when
    ``env`` is a unit-test mock (a ``MagicMock`` is not an ``nn.Module``)."""
    ids: set[int] = set()
    env = getattr(self, "env", None)
    if env is None:
        return ids
    candidates: list[Any] = [
        getattr(env, "generator", None),
        getattr(env, "discriminator", None),
    ]
    losses = getattr(env, "losses", None)
    if isinstance(losses, dict):
        candidates += list(losses.values())
    for module in candidates:
        if isinstance(module, nn.Module):
            ids.update(id(p) for p in module.parameters())
    return ids


def strategy_state_dict(self) -> dict[str, Any]:
    """Serialisable state for every strategy-OWNED module / parameter.

    Auto-discovered from instance attributes (sorted for determinism) so a new
    strategy that builds an owned module is checkpointed WITHOUT a per-strategy
    edit. Objects reachable from ``self.env`` are excluded — they round-trip
    through their own checkpoint paths and must not be double-saved. Handles
    both ``nn.Module`` (state-dict) and bare ``nn.Parameter`` (e.g. spin_sde's
    diffusion coefficient). The random streams named in
    :attr:`checkpointed_streams` are saved under ``generators``.
    """
    env_ids = self._env_owned_param_ids()
    modules: dict[str, Any] = {}
    params: dict[str, Any] = {}
    for name in sorted(vars(self)):
        obj = vars(self)[name]
        if isinstance(obj, nn.Parameter):
            if id(obj) not in env_ids:
                params[name] = obj.detach().cpu()
        elif isinstance(obj, nn.Module):  # noqa: SIM102
            # Owns state iff it has >=1 parameter the env does not.
            if any(id(p) not in env_ids for p in obj.parameters()):
                modules[name] = obj.state_dict()
    generators = generator_states(self, type(self).checkpointed_streams)
    counters = {name: int(getattr(self, name)) for name in type(self).checkpointed_counters}
    state = {"modules": modules, "params": params, "generators": generators}
    state["counters"] = counters
    # A loss with buffers but no parameter (a running normaliser) is saved nowhere else.
    losses = {name: m.loss_state_dict() for name, m in self._stateful_losses().items()}
    if losses:
        state["losses"] = losses
    return state


def _stateful_losses(self) -> dict[str, nn.Module]:
    """``env.losses`` entries holding a module that defines ``loss_state_dict``, by name."""
    losses = getattr(getattr(self, "env", None), "losses", None)
    if not isinstance(losses, dict):
        return {}
    found: dict[str, nn.Module] = {}
    for name, loss in losses.items():
        if not isinstance(loss, nn.Module):
            continue
        owner = next((m for m in loss.modules() if hasattr(type(m), "loss_state_dict")), None)
        if owner is not None:
            found[name] = owner
    return found


def owned_modules(self) -> dict[str, nn.Module]:
    """Modules this strategy registered with :meth:`register_owned_module`, by name."""
    return dict(self._owned_modules)


def register_owned_module(
    self, name: str, module: nn.Module, *, own_optimizer: bool = False
) -> nn.Module:
    """Record a module the strategy built outside ``env.models``; return it unchanged.

    Under ``ddp`` the module is wrapped so its gradients are all-reduced, and its forward
    must then go through :meth:`call_owned`. Under ``fsdp`` or ``deepspeed`` this raises,
    because the module is built after the optimizer and cannot be sharded into it, unless
    ``own_optimizer``: the module then has an optimizer that holds nothing else, and is
    replicated beside the sharded model. Its step config must say ``own_optimizer: True``.
    Every rank must register at the same point of the run, since DDP construction
    broadcasts parameters.
    """
    from spectramr.infrastructure.distributed.distributed_training import RankUtility
    from spectramr.infrastructure.distributed.owned_modules import (
        OWNED_MODULE,
        OWNED_OPTIMIZED_MODULE,
        wrap_owned_module,
    )

    wrapper = wrap_owned_module(
        module,
        owner=type(self).__name__,
        name=name,
        parallel=getattr(self.config, "parallel", None),
        device=self.device,
        mechanism=OWNED_OPTIMIZED_MODULE if own_optimizer else OWNED_MODULE,
    )
    self._owned_modules[name] = module
    if wrapper is None:
        self._owned_wrappers.pop(name, None)
    else:
        self._owned_wrappers[name] = wrapper
        if RankUtility.is_main_rank():
            logger.info("[Parallel] %s.%s wrapped with DDP", type(self).__name__, name)
    return module


def call_owned(self, name: str, *args: Any, **kwargs: Any) -> Any:
    """Run an owned module's forward, through its DDP wrapper when it has one."""
    return self._owned_wrappers.get(name, self._owned_modules[name])(*args, **kwargs)


def inner_for_call(self, model: nn.Module, name: str) -> nn.Module:
    """The inner module of ``model``, to call ``name`` on outside its wrapped forward.

    With gradients on, such a call skips the wrapper's reducer, so it is refused under
    ddp, fsdp and deepspeed (``refuse_outside_forward_call``, the same verdict the audit
    gives a declared ``call``); under none and dp it runs on the inner module. Under
    ``no_grad`` (validation, sampling) nothing is reduced, so any backend may run it.
    """
    from spectramr.core.module_utils import unwrap_model
    from spectramr.infrastructure.distributed.owned_modules import (
        refuse_outside_forward_call,
    )

    if torch.is_grad_enabled():
        refuse_outside_forward_call(
            getattr(getattr(self, "config", None), "parallel", None),
            owner=type(self).__name__,
            name=name,
        )
    return unwrap_model(model)


def forward_of(self, name: str) -> nn.Module:
    """The module to call for attribute ``name``: its DDP wrapper when the strategy
    registered and wrapped it, else the attribute itself.

    For a strategy whose networks are either its own (registered) or aliases of an
    ``env`` model, which the parallel backend already wrapped.
    """
    wrapper = self._owned_wrappers.get(name)
    return wrapper if wrapper is not None else getattr(self, name)


def checkpoint_models(self) -> dict[str, nn.Module]:
    """Strategy-owned models saved as whole ``models`` entries, keyed ``stage:<name>``.

    Unlike :meth:`strategy_state_dict`, each entry is a model in its own right: the
    checkpoint gathers it like the generator and ``weights(ref, key, ...)`` reads it.
    The base owns none.
    """
    return {}


def _materialize_owned_state(self, state: dict[str, Any]) -> None:
    """Build the owned modules a fresh strategy creates lazily, before restore.

    A strategy that builds a module or parameter after ``__init__`` (sized by
    the first batch, or copied from the generator) overrides this to rebuild
    each saved entry, registering any ``opt_g`` param group in the order
    training added it. The default builds nothing.
    """


def check_strategy_state(self, state: dict[str, Any] | None) -> None:
    """Refuse a ``strategy`` part this strategy cannot restore whole.

    ``resume`` calls it before loading anything, with ``None`` when the file has no
    strategy part, so a refusal leaves the run untouched. The base refuses only a file
    that lacks the state of a live stateful loss, or holds one for a loss not built.

    Raises:
        RuntimeError: The saved loss states and the live stateful losses differ.
    """
    self._check_loss_states(state)


def _check_loss_states(self, state: dict[str, Any] | None) -> None:
    """Raise unless ``state`` holds a loss state for exactly the live stateful losses."""
    live = set(self._stateful_losses())
    saved = set((state or {}).get("losses") or {})
    if live - saved:
        raise RuntimeError(
            f"Checkpoint carries no state for the stateful losses {sorted(live - saved)}; "
            "resume would restart the ring normaliser cold."
        )
    if saved - live:
        raise RuntimeError(
            f"Checkpoint carries loss state for {sorted(saved - live)}, which this run does "
            "not build; the saved state would go unplaced."
        )


def load_strategy_state_dict(
    self, state: dict[str, Any] | None, *, load_optimizer: bool = True
) -> None:
    """Restore owned modules / parameters captured by ``strategy_state_dict``.

    ``load_optimizer`` is resume's ``checkpoint.load_optimizer_state`` gate, for a
    strategy that owns optimizers (#2964); the base owns none and ignores it.

    A no-op for ``None``/empty state (older checkpoints, or strategies that own
    nothing), so it is forward/backward compatible. Lazily built entries are
    first rebuilt by :meth:`_materialize_owned_state`. Modules are restored via
    ``load_state_dict``; bare parameters via an in-place ``copy_`` onto the
    live parameter so the optimizer's param references stay valid. Random
    streams are restored by
    :func:`~spectramr.infrastructure.training.strategies.rng_streams.restore_generator_states`
    (rank 0 resumes its saved stream, other ranks reseed from it).

    Raises:
        RuntimeError: A saved module or parameter has no live attribute of the
            same kind to restore into, or the saved loss states differ from the live
            stateful losses (``_check_loss_states``).
    """
    if not state:
        return
    self._check_loss_states(state)
    self._materialize_owned_state(state)
    expected = {"modules": nn.Module, "params": nn.Parameter}
    unplaced = [
        f"{kind}.{name}"
        for kind, cls in expected.items()
        for name in state.get(kind, {})
        if not isinstance(getattr(self, name, None), cls)
    ]
    if unplaced:
        # Skipping these would resume with freshly initialised weights while
        # reporting a successful restore (#2820).
        raise RuntimeError(
            f"Strategy state entries {unplaced} have no target of the saved kind on "
            f"{type(self).__name__}. A module built after __init__ must be rebuilt "
            "in _materialize_owned_state."
        )
    restore_generator_states(self, state.get("generators"))
    # Checkpoints written before counters were saved carry no "counters" key and skip this.
    for name, value in state.get("counters", {}).items():
        setattr(self, name, int(value))
    for name, sd in state.get("modules", {}).items():
        getattr(self, name).load_state_dict(sd)
    for name, tensor in state.get("params", {}).items():
        param = getattr(self, name)
        with torch.no_grad():
            param.copy_(tensor.to(param.device))
    live_losses = self._stateful_losses()
    for name, loss_state in state.get("losses", {}).items():
        live_losses[name].load_loss_state_dict(loss_state)
