"""``model_kwargs.legacy_checkpoint_markers``: the legal facts and values, validated at build."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.blocks.noise_unit_encoding import NETWORK_KSPACE_UNITS
from spectramr.models.blocks.timestep_embedding import VALID_TIMESTEP_SCALES
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    _T_SCALE_MARKER_PREFIX,
    KSPACE_GENERATOR_ARCH_VERSION_KEY,
    NETWORK_UNITS_MARKER_PREFIX,
    OUTPUT_RESIDUAL_INPUT_KEY,
    OUTPUT_RESIDUAL_NONE_KEY,
    VALID_OUTPUT_RESIDUALS,
)
from spectramr.models.generators.kspace_geometry_stamp import (
    GEOMETRY_RULE_KEY,
    GEOMETRY_RULE_VALUES,
)
from spectramr.models.generators.kspace_legacy_declaration import (
    LEGACY_MARKERS_ATTR,
    LEGACY_MARKERS_KNOB,
    declared_marker,
)

ARCH_VERSION = "arch_version"
OUTPUT_RESIDUAL = "output_residual"
NETWORK_UNITS = "network_kspace_units"
TIMESTEP_SCALE = "timestep_embedding_scale"
GEOMETRY_RULE = "geometry_rule"

#: Fact name -> legal declared values, each from the owner the guard compares against.
FACT_VALUES: dict[str, tuple[Any, ...]] = {
    OUTPUT_RESIDUAL: VALID_OUTPUT_RESIDUALS,
    NETWORK_UNITS: tuple(NETWORK_KSPACE_UNITS),
    TIMESTEP_SCALE: tuple(sorted(VALID_TIMESTEP_SCALES)),
    GEOMETRY_RULE: tuple(GEOMETRY_RULE_VALUES),
}


def fact_markers(state_dict: dict, prefix: str, marker_prefix: str) -> list[str]:
    """The values a fact's marker buffers carry, read off ``<prefix><marker_prefix><value>`` keys.

    Dotted remainders are parameters of a submodule that merely shares the prefix, not markers.
    """
    start = prefix + marker_prefix
    return sorted(
        k[len(start) :] for k in state_dict if k.startswith(start) and "." not in k[len(start) :]
    )


def unmarked_undeclared_facts(module: Any, state_dict: dict, prefix: str) -> dict[str, object]:
    """Fact -> legal values, for each fact ``state_dict`` carries no marker for and nothing declares.

    A kspace_former's residual is never declarable (its guard has its own refusal), so it is absent.
    """
    unmarked = {
        ARCH_VERSION: prefix + KSPACE_GENERATOR_ARCH_VERSION_KEY not in state_dict,
        OUTPUT_RESIDUAL: not getattr(module, "_residual_owner_marked", False)
        and prefix + OUTPUT_RESIDUAL_INPUT_KEY not in state_dict
        and prefix + OUTPUT_RESIDUAL_NONE_KEY not in state_dict,
        NETWORK_UNITS: not fact_markers(state_dict, prefix, NETWORK_UNITS_MARKER_PREFIX),
        TIMESTEP_SCALE: not fact_markers(state_dict, prefix, _T_SCALE_MARKER_PREFIX),
        GEOMETRY_RULE: prefix + GEOMETRY_RULE_KEY not in state_dict,
    }
    legal = {ARCH_VERSION: "a positive integer", **FACT_VALUES}
    return {
        fact: legal[fact]
        for fact, missing in unmarked.items()
        if missing and declared_marker(module, fact) is None
    }


def legacy_markers_defects(value: object, backbone_type: object = None) -> list[str]:
    """Why a declared ``legacy_checkpoint_markers`` is illegal, as messages (empty = legal)."""
    if value is None:
        return []
    if not isinstance(value, Mapping):
        return [f"{LEGACY_MARKERS_KNOB} must be a mapping of fact name to value, got {value!r}."]
    facts = [ARCH_VERSION, *FACT_VALUES]
    defects = []
    for fact, declared in value.items():
        if fact == ARCH_VERSION:
            if isinstance(declared, bool) or not isinstance(declared, int) or declared < 1:
                defects.append(f"{LEGACY_MARKERS_KNOB}.{fact} must be a positive integer.")
        elif fact not in FACT_VALUES:
            defects.append(f"{LEGACY_MARKERS_KNOB} has no fact {fact!r}; facts: {facts}.")
        elif declared not in FACT_VALUES[fact]:
            defects.append(
                f"{LEGACY_MARKERS_KNOB}.{fact}={declared!r} is not one of {list(FACT_VALUES[fact])}."
            )
    if OUTPUT_RESIDUAL in value and backbone_type == "kspace_former":
        defects.append(
            f"{LEGACY_MARKERS_KNOB}.{OUTPUT_RESIDUAL} cannot apply to backbone_type='kspace_former': "
            "an unmarked kspace_former checkpoint added the input in its trunk and never loads."
        )
    return defects


def stamp_legacy_markers(module: Any, value: object, backbone_type: object = None) -> None:
    """Validate the declaration, raising on the first defect, and keep it for the load hooks."""
    defects = legacy_markers_defects(value, backbone_type)
    if defects:
        raise ConfigurationError(defects[0])
    setattr(module, LEGACY_MARKERS_ATTR, dict(value or {}))


__all__ = [
    "ARCH_VERSION",
    "FACT_VALUES",
    "GEOMETRY_RULE",
    "LEGACY_MARKERS_KNOB",
    "NETWORK_UNITS",
    "OUTPUT_RESIDUAL",
    "TIMESTEP_SCALE",
    "fact_markers",
    "legacy_markers_defects",
    "stamp_legacy_markers",
    "unmarked_undeclared_facts",
]
