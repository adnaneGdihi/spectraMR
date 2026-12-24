"""The diffusion horizon T a cold-diffusion generator was built with, stamped into its state dict.

Under the default integer timestep embedding no parameter shape depends on T, so a
checkpoint fitted to a 29-rung ladder would load strictly into a 35-rung model and every
timestep index would then name a different acceleration. The stamp makes that load fail.

A checkpoint written before the stamp carries no key. Its T is taken, in order, from the
run record the checkpoint loader ties to it (:func:`horizon_load_scope`, filled by
``infrastructure.checkpointing.horizon_evidence``), else from the arm's assertion
``model_kwargs.legacy_checkpoint_timesteps``; the two must agree. Without either the load
is refused. ``model_kwargs.cross_horizon_weights: allow`` lets a weights-only transfer
cross ladders on purpose; a resume never may.

Forward compatibility is one way: a checkpoint this build writes carries this buffer, the
attention blocks' ``attention_arch_version`` and the ``pe_gap``
rule stamp (``kspace_geometry_stamp``), so a build older than them cannot load it strictly.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.blocks.kspace_grid_positions import (
    _refuse_other_version as _refuse_other_attention_arch,
)

logger = logging.getLogger(__name__)

HORIZON_KEY = "diffusion_num_timesteps"
LEGACY_TIMESTEPS_KNOB = "legacy_checkpoint_timesteps"
CROSS_HORIZON_KNOB = "cross_horizon_weights"
CROSS_HORIZON_POLICIES = ("refuse", "allow")
#: Plain attributes the load hook reads, so it never touches a (possibly sharded) buffer.
_BUILT_ATTR = "_horizon_timesteps"
_LEGACY_ATTR = "_legacy_checkpoint_timesteps"
_CROSS_ATTR = "_cross_horizon_weights"
_LEGACY_LADDER_YAML = "experiment_11_ladder_29.yaml"
_INFERENCE_VERBS = "spectramr infer / predict / export / campaign infer / campaign evaluate"
_WARNED: set[tuple[int, int | None]] = set()


@dataclass(frozen=True)
class HorizonLoad:
    """What the checkpoint loader knows about the file being loaded."""

    #: T from the run record written with the checkpoint; None when no record ties to it.
    recorded: int | None
    record: str | None
    #: A resume restores optimizer and step state, so it never crosses ladders.
    resume: bool


_LOAD: ContextVar[HorizonLoad | None] = ContextVar("kspace_horizon_load", default=None)


@contextmanager
def horizon_load_scope(recorded: int | None, record: str | None, *, resume: bool) -> Iterator[None]:
    """Every horizon hook fired inside reads this checkpoint's recorded T and load kind."""
    token = _LOAD.set(HorizonLoad(recorded, record, resume))
    try:
        yield
    finally:
        _LOAD.reset(token)


def legacy_timesteps_defects(value: object, num_timesteps: int | None) -> list[str]:
    """Why a declared ``legacy_checkpoint_timesteps`` is illegal, as messages (empty = legal)."""
    if value is None:
        return []
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return [f"{LEGACY_TIMESTEPS_KNOB} must be a positive integer, got {value!r}."]
    if num_timesteps is not None and value != num_timesteps:
        return [
            f"{LEGACY_TIMESTEPS_KNOB}={value} but this arm declares T={num_timesteps}; an "
            "unstamped checkpoint loads only into a model on the ladder it was trained on. "
            f"Use the arm YAML that carries the T={value} ladder."
        ]
    return []


def cross_horizon_defects(value: object) -> list[str]:
    """Why a declared ``cross_horizon_weights`` is illegal (empty = legal; absent = refuse)."""
    if value is None or value in CROSS_HORIZON_POLICIES:
        return []
    return [f"{CROSS_HORIZON_KNOB} must be one of {list(CROSS_HORIZON_POLICIES)}, got {value!r}."]


def model_kwargs_horizon(kw: Mapping[str, Any]) -> int | None:
    """The T an arm's ``model_kwargs`` declare, when they declare one."""
    for key in ("timesteps", "num_timesteps"):
        if kw.get(key) is not None:
            return int(kw[key])
    return None


def stamp_horizon(
    module: nn.Module, num_timesteps: int, legacy_timesteps: object, cross_horizon: object = None
) -> None:
    """Register the T buffer and the hook that refuses a checkpoint from another ladder."""
    defects = legacy_timesteps_defects(legacy_timesteps, num_timesteps)
    defects += cross_horizon_defects(cross_horizon)
    if defects:
        raise ConfigurationError(defects[0])
    setattr(module, _BUILT_ATTR, int(num_timesteps))
    setattr(module, _LEGACY_ATTR, legacy_timesteps)
    setattr(module, _CROSS_ATTR, "refuse" if cross_horizon is None else str(cross_horizon))
    module.register_buffer(HORIZON_KEY, torch.tensor(int(num_timesteps), dtype=torch.long))
    module.register_load_state_dict_pre_hook(_refuse_other_horizon)


def _refuse_retired_attention_first(module: nn.Module, state_dict: dict, prefix: str) -> None:
    # Children's hooks run after this one; an old attention block is the verdict that decides.
    for name, child in module.named_modules():
        if name and hasattr(child, "_attention_arch_expected"):
            _refuse_other_attention_arch(child, state_dict, f"{prefix}{name}.")


def _refuse_other_horizon(module: nn.Module, state_dict: dict, prefix: str, *args: Any) -> None:
    built = getattr(module, _BUILT_ATTR)
    legacy = getattr(module, _LEGACY_ATTR)
    scope = _LOAD.get()
    recorded = scope.recorded if scope is not None else None
    resume = scope is not None and scope.resume
    found = state_dict.get(prefix + HORIZON_KEY)
    if found is None and legacy is not None and recorded is not None and legacy != recorded:
        _refuse_retired_attention_first(module, state_dict, prefix)
        raise ConfigurationError(
            f"model_kwargs.{LEGACY_TIMESTEPS_KNOB}={legacy} asserts the checkpoint's ladder, "
            f"but the run record written with it ({scope.record}) says T={recorded}. Remove "
            "the assertion or load the checkpoint with the arm YAML of its own ladder."
        )
    source = int(found) if found is not None else (recorded if recorded is not None else legacy)
    if source == built:
        state_dict[prefix + HORIZON_KEY] = torch.tensor(built, dtype=torch.long)
        return
    if getattr(module, _CROSS_ATTR) == "allow" and not resume:
        if (built, source) not in _WARNED:
            _WARNED.add((built, source))
            logger.warning(
                "[horizon] %s: transferring weights from a T=%s checkpoint into a T=%d model; "
                "timestep indices name different accelerations.",
                CROSS_HORIZON_KNOB,
                "unknown" if source is None else source,
                built,
            )
        state_dict[prefix + HORIZON_KEY] = torch.tensor(built, dtype=torch.long)
        return
    _refuse_retired_attention_first(module, state_dict, prefix)
    resume_note = (
        f" A resume never crosses ladders, {CROSS_HORIZON_KNOB}: allow included."
        if resume
        else f" To transfer weights across ladders on purpose (never a resume), declare "
        f"model.model_kwargs.{CROSS_HORIZON_KNOB}: allow."
    )
    if source is None:
        raise ConfigurationError(
            f"Checkpoint carries no '{HORIZON_KEY}' stamp and no run record written with it "
            f"(resolved_config_run_<id>.json matching its config_fingerprint) names its "
            f"ladder; this arm declares T={built}. If it was trained on a T={built} ladder, "
            f"declare model.model_kwargs.{LEGACY_TIMESTEPS_KNOB}: {built}, or pass "
            f"--legacy-checkpoint-timesteps {built} on {_INFERENCE_VERBS}; otherwise start "
            "the arm fresh or load it with the arm YAML that carries its ladder "
            f"({_LEGACY_LADDER_YAML} for the 29-rung cohort).{resume_note}"
        )
    raise ConfigurationError(
        f"Checkpoint was trained on a T={source} ladder; this arm declares T={built}; "
        "timestep indices do not mean the same acceleration. Start the arm fresh, or "
        "load it with the arm YAML that carries the old ladder "
        f"({_LEGACY_LADDER_YAML} for T=29).{resume_note}"
    )


__all__ = [
    "CROSS_HORIZON_KNOB",
    "CROSS_HORIZON_POLICIES",
    "HORIZON_KEY",
    "LEGACY_TIMESTEPS_KNOB",
    "HorizonLoad",
    "cross_horizon_defects",
    "horizon_load_scope",
    "legacy_timesteps_defects",
    "model_kwargs_horizon",
    "stamp_horizon",
]
