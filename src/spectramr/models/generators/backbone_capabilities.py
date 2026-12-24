"""What a registered ``backbone_type`` declares about itself, readable without building it.

The generator and the config audit used to decide timestep, mask, contrast and knob handling
from name lists. A registered backbone now declares those facts on its registration, so the
config-time checks read the declaration and a new backbone adds no name anywhere else.
This module is the one owner of the table; ``backbone_builders.register_backbone`` writes
into it and must stay the only writer.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from spectramr.models.generators.kwarg_namespace import keys_with_prefix

__all__ = [
    "BACKBONE_CAPABILITIES",
    "BackboneCapabilities",
    "KnobRule",
    "backbone_capabilities",
    "backbone_reads_timestep",
    "declare_capabilities",
    "declared_capabilities",
    "is_finite_positive",
    "is_int_at_least",
    "backbone_knob_defects",
    "knob_table_defects",
    "score_prior_backbones",
    "timestep_reading_backbones",
]


@dataclass(frozen=True)
class BackboneCapabilities:
    """The conditioning and knob facts a backbone's ``forward`` and builder honour."""

    reads_timestep: bool = True
    #: Separates rungs only if each rung's mask is unique (a nested ladder): assumed, not checked.
    reads_mask: bool = False
    reads_contrast: bool = True
    #: ``ScoreSDEEngine`` trains the network by denoising score matching; the audit and
    #: the generator's ``score_prior`` read this, never a name list.
    trains_by_score_matching: bool = False
    #: Receives the coil maps; None = decided per instance by the backbone's own knob.
    reads_coil_maps: bool | None = None
    #: Runs on any even coil-image width with one parameter tree; the bridge then checks
    #: only that the width is even and keeps every coil it is handed.
    coil_agnostic: bool = False
    #: Receives ``anchor_kspace``, the generator's measured k-space on the acquisition's ACS
    #: box: one tensor per measurement, the same at every rung.
    reads_measurement: bool = False
    #: A declared ``num_contrasts`` this backbone ignores is refused, not recorded (it would drop in silence).
    refuses_ignored_contrast: bool = False
    knob_defects: Callable[[Mapping[str, Any]], list[str]] | None = None


BACKBONE_CAPABILITIES: dict[str, BackboneCapabilities] = {}


def declare_capabilities(names: tuple[str, ...], capabilities: BackboneCapabilities) -> None:
    """Record ``capabilities`` for every spelling of one backbone."""
    for name in names:
        BACKBONE_CAPABILITIES[name] = capabilities


def backbone_capabilities(backbone_type: str) -> BackboneCapabilities | None:
    """The registered declaration, or None for a backbone outside the registry."""
    return BACKBONE_CAPABILITIES.get(backbone_type)


def score_prior_backbones() -> frozenset[str]:
    """Every registered spelling whose network trains by score matching; raises if none."""
    # Lazy: the table fills as backbone_builders and its sibling builders register.
    from spectramr.models.generators import backbone_builders  # noqa: F401

    names = frozenset(n for n, c in BACKBONE_CAPABILITIES.items() if c.trains_by_score_matching)
    if not names:
        raise RuntimeError(
            "no registered backbone declares trains_by_score_matching; the backbone "
            "registry did not load, so a score-prior arm cannot be recognised."
        )
    return names


def backbone_knob_defects(backbone_type: str, kw: Mapping[str, Any]) -> list[str]:
    """The backbone's own knob and seat checks over ``kw``; empty for one that declares none."""
    own = BACKBONE_CAPABILITIES.get(backbone_type)
    return own.knob_defects(kw) if own is not None and own.knob_defects is not None else []


@dataclass(frozen=True)
class KnobRule:
    """One ``model_kwargs`` knob: its default and the values it accepts."""

    default: Any
    legal: str
    accepts: Callable[[Any], bool]


def is_int_at_least(minimum: int) -> Callable[[Any], bool]:
    """An integer (never a bool) no smaller than ``minimum``."""
    return lambda v: isinstance(v, int) and not isinstance(v, bool) and v >= minimum


def is_finite_positive(value: Any) -> bool:
    """A finite real number above zero (never a bool)."""
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def knob_table_defects(
    backbone_type: str, prefix: str, table: Mapping[str, KnobRule], kw: Mapping[str, Any]
) -> list[str]:
    """Unknown keys under ``prefix`` and declared values outside their rule; null takes the default."""
    defects = [
        f"model_kwargs.{key} is not a knob of backbone_type: {backbone_type}; "
        f"it reads {list(table)}."
        for key in keys_with_prefix(kw, prefix)
        if key not in table
    ]
    for key, rule in table.items():
        value = kw.get(key)
        if value is not None and not rule.accepts(value):
            defects.append(f"model_kwargs.{key} must be {rule.legal}, got {value!r}.")
    return defects


def declared_capabilities(backbone_type: str) -> BackboneCapabilities | None:
    """The registration's declaration, or None for an unregistered name."""
    # Lazy: the registry table fills as backbone_builders and its sibling builders register.
    from spectramr.models.generators import backbone_builders  # noqa: F401

    return BACKBONE_CAPABILITIES.get(backbone_type)


def backbone_reads_timestep(backbone_type: str) -> bool:
    """Whether the diffusion timestep reaches ``backbone_type``: the one decider, from its caps."""
    caps = declared_capabilities(backbone_type)
    if caps is None:
        known = sorted(BACKBONE_CAPABILITIES)
        raise ValueError(f"Unknown backbone_type {backbone_type!r}. Supported: {known}.")
    return caps.reads_timestep


def timestep_reading_backbones() -> list[str]:
    """Every declared backbone the timestep reaches, sorted (for refusal messages)."""
    return sorted(n for n in BACKBONE_CAPABILITIES if backbone_reads_timestep(n))
