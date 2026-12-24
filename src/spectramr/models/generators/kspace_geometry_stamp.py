"""The rule a cold-diffusion generator's ``pe_gap`` geometry plane was trained with.

``pe_gap`` was once the column gap over W for every mask family. It now follows the
declared family (:func:`~spectramr.models.blocks.kspace_geometry_encoding.phase_encode_gap`):
the column gap for a column family, the row gap over H for a row family, a 2-D
city-block distance for a family without a line axis. No parameter shape changes, so
a checkpoint trained on the old plane would load strictly and condition on another
input. Every build carries the stamp, the column rule included, so a missing stamp means
the checkpoint predates it: it loads only when ``legacy_checkpoint_markers`` declares
``geometry_rule`` (:mod:`~spectramr.models.generators.kspace_legacy_declaration`).

``model.model_kwargs.kspace_pe_gap_rule: column`` builds the pre-change plane for any
family, so an arm keeps a checkpoint trained before the change by declaring it; the
stamp records the rule built, never the declaration.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators.kspace_legacy_declaration import (
    declared_marker,
    unmarked_message,
)

GEOMETRY_RULE_KEY = "kspace_pe_gap_rule"
#: The ``model_kwargs`` knob: ``family`` follows the declared mask family, ``column``
#: is the pre-change column gap for every family.
PE_GAP_RULE_KNOB = "kspace_pe_gap_rule"
PE_GAP_RULES: tuple[str, ...] = ("family", "column")
DEFAULT_PE_GAP_RULE = "family"
#: Stamp codes by ``line_dim``; the column rule (-1) is also stamped when no pe_gap plane is built.
_RULE_CODES: dict[int | None, int] = {-1: 1, -2: 2, None: 3}
_COLUMN_CODE = 1
_RULE_NAMES: dict[int, str] = {
    1: "the column gap over W",
    2: "the row gap over H",
    3: "the 2-D city-block distance to the nearest known bin",
}
#: The names a ``legacy_checkpoint_markers.geometry_rule`` declaration may use.
GEOMETRY_RULE_VALUES: dict[str, int] = {"column": 1, "row": 2, "city_block": 3}
#: A plain attribute the load hook reads, so it never touches a (possibly sharded) buffer.
_RULE_ATTR = "_pe_gap_rule"
_SETTING_ATTR = "_pe_gap_rule_setting"


def pe_gap_rule_defects(value: object, planes: tuple[str, ...] | None) -> list[str]:
    """Why a declared ``kspace_pe_gap_rule`` is illegal (empty = legal; absent = family).

    ``planes`` are the geometry planes the arm builds; ``None`` skips the inert check
    when the planes declaration is itself the defect.
    """
    if value is None:
        return []
    if value not in PE_GAP_RULES:
        return [f"{PE_GAP_RULE_KNOB} must be one of {list(PE_GAP_RULES)}, got {value!r}."]
    if planes is not None and "pe_gap" not in planes:
        return [
            f"{PE_GAP_RULE_KNOB} selects the pe_gap plane's rule, and this arm builds no "
            "pe_gap plane (backbone without geometry planes, or kspace_geometry_planes "
            "without pe_gap). Remove the key."
        ]
    return []


def geometry_line_dim(setting: str, family_line_dim: int | None) -> int | None:
    """The ``line_dim`` the plane builder gets: the family's, or -1 (column gap) for ``column``.

    ``setting`` is already legal: :func:`pe_gap_rule_defects` is its one validator.
    """
    return -1 if setting == "column" else family_line_dim


def pe_gap_rule(planes: tuple[str, ...], line_dim: int | None) -> int:
    """The stamp code of the built ``pe_gap`` rule; the column code when no ``pe_gap`` plane is built."""
    if "pe_gap" not in planes:
        return _COLUMN_CODE
    return _RULE_CODES[line_dim]


def watch_geometry_rule(module: nn.Module) -> None:
    """Register the refusing hook; before the horizon hook, whose remedy cannot help here."""
    setattr(module, _RULE_ATTR, _COLUMN_CODE)
    setattr(module, _SETTING_ATTR, DEFAULT_PE_GAP_RULE)
    module.register_load_state_dict_pre_hook(_refuse_other_rule)


def stamp_geometry_rule(
    module: nn.Module, planes: tuple[str, ...], line_dim: int | None, *, setting: str
) -> None:
    """Record the built rule and make it a state-dict buffer, the column rule included."""
    rule = pe_gap_rule(planes, line_dim)
    setattr(module, _RULE_ATTR, rule)
    setattr(module, _SETTING_ATTR, setting)
    module.register_buffer(GEOMETRY_RULE_KEY, torch.tensor(rule, dtype=torch.long))


def _refuse_other_rule(module: nn.Module, state_dict: dict, prefix: str, *args: Any) -> None:
    found = state_dict.get(prefix + GEOMETRY_RULE_KEY)
    built = getattr(module, _RULE_ATTR)
    if found is None:
        declared = declared_marker(module, "geometry_rule")
        if declared is None:
            # Deferred: the vocabulary owner imports this module for GEOMETRY_RULE_VALUES.
            from spectramr.models.generators.kspace_cold_diffusion.legacy_markers import (
                unmarked_undeclared_facts,
            )

            raise ConfigurationError(
                unmarked_message(
                    "geometry_rule",
                    GEOMETRY_RULE_KEY,
                    list(GEOMETRY_RULE_VALUES),
                    unmarked_undeclared_facts(module, state_dict, prefix),
                )
            )
        # A declared legacy checkpoint is given the marker the build expects, so strict loads pass.
        found = torch.tensor(GEOMETRY_RULE_VALUES[declared], dtype=torch.long)
        state_dict[prefix + GEOMETRY_RULE_KEY] = found
    saved = int(found)
    if saved == built:
        return
    if saved == _COLUMN_CODE:
        remedy = (
            f"retrain the arm, or declare model.model_kwargs.{PE_GAP_RULE_KNOB}: column "
            "to keep the pre-change plane"
        )
    elif getattr(module, _SETTING_ATTR) == "column":
        remedy = (
            f"this checkpoint was trained under {PE_GAP_RULE_KNOB}: family, so remove "
            f"the {PE_GAP_RULE_KNOB}: column declaration"
        )
    else:
        remedy = (
            "retrain the arm, with pe_gap or with it dropped from "
            "model.model_kwargs.kspace_geometry_planes"
        )
    raise ConfigurationError(
        f"Checkpoint's pe_gap geometry plane is {_RULE_NAMES.get(saved, f'rule {saved}')}; "
        f"this build computes {_RULE_NAMES[built]}. The pe_gap plane now follows the "
        "declared mask family: a 2-D distance for a family without a line axis (radial, "
        "spiral, random, gaussian, variable-density, golden-angle spokes) and the row gap "
        "for a row family, where it was the column gap for every family before. The "
        f"weights were fitted to another input plane: {remedy}."
    )


__all__ = [
    "DEFAULT_PE_GAP_RULE",
    "GEOMETRY_RULE_KEY",
    "GEOMETRY_RULE_VALUES",
    "PE_GAP_RULES",
    "PE_GAP_RULE_KNOB",
    "geometry_line_dim",
    "pe_gap_rule",
    "pe_gap_rule_defects",
    "stamp_geometry_rule",
    "watch_geometry_rule",
]
