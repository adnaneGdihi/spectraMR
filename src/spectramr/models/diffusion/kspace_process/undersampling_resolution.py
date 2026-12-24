"""Resolve the undersampling process kwargs from an acceleration config."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.acceleration import AccelerationConfigSchema
from spectramr.infrastructure.physics.line_axis import line_axis_for
from spectramr.infrastructure.physics.sampling.family_queries import FAMILY_KNOBS
from spectramr.models.diffusion.kspace_process import sampling_surfaces
from spectramr.models.diffusion.kspace_process.sampling_surfaces import (
    UNDECLARED_DENSITY_POWER,
    SamplingSurfaces,
    _as_mapping,
    _declared_keys,
    _mask_family,
    undeclared_density_power,
)

logger = logging.getLogger(__name__)


#: The conflict message of the phase-encode axis, which has no block field or default.
AXIS_CONFLICT = (
    "phase_encode_axis is declared twice: {block!r} from "
    "data.acquisition and {kwargs!r} from model_kwargs. Declare it once."
)


def inert_density_power(
    acceleration_config: Any = None,
    overrides: Mapping[str, Any] | None = None,
    *,
    block_path: str = "undersampling",
) -> str | None:
    """Why a declared ``density_power`` changes nothing on this block's family, or None.

    The audit witness ``undersampling_density_power_is_read`` refuses on this message.
    """
    accel = _as_mapping(acceleration_config)
    nested = [accel.get("schedule_kwargs") or {}, (overrides or {}).get("schedule_kwargs") or {}]
    declared = "density_power" in _declared_keys(acceleration_config, accel) or any(
        "density_power" in block for block in nested
    )
    if not declared:
        return None
    from spectramr.infrastructure.physics.sampling import family_reads_density_power

    family = _mask_family(acceleration_config, overrides)
    try:
        if family_reads_density_power(family):
            return None
    except ValueError:
        return None  # an unknown family is refused at build, not here
    return (
        f"{block_path}.density_power is declared, but acceleration_type={family!r} does not "
        f"read it, so the value changes nothing. Remove it from `{block_path}:`."
    )


#: What a dump of the block carries for each family knob when the arm declared none.
_SCHEMA_DEFAULTS = {n: AccelerationConfigSchema.model_fields[n].default for n in FAMILY_KNOBS}


def _forward_family_knobs(
    surfaces: SamplingSurfaces,
    nested: Mapping[str, Any] | None,
    family: Any,
    schedule_kwargs: dict[str, Any],
) -> None:
    """Forward declared family knobs, refusing one the family ignores or one it cannot draw without."""
    from spectramr.infrastructure.physics.sampling import (
        family_max_acceleration,
        family_reads_kwarg,
        family_required_kwargs,
    )

    for name in FAMILY_KNOBS:
        value = surfaces.block[name] if name in surfaces.declared else surfaces.kwargs.get(name)
        if value is None:
            continue
        held = (nested or {}).get(name)
        if held is not None and held != value:
            raise ValueError(
                f"undersampling.{name} is declared twice with different values: {value!r} "
                f"and schedule_kwargs.{name}={held!r}. Declare it in one place (NN17)."
            )
        try:
            reads = family_reads_kwarg(family, name)
        except ValueError:
            reads = True  # an unknown family is refused at build, not here
        if not reads and value == _SCHEMA_DEFAULTS.get(name):
            continue  # a dump carries the default of every field
        if not reads:
            raise ValueError(
                f"undersampling.{name} is declared, but mask_type={family!r} does not read it. "
                "Remove it from the block."
            )
        schedule_kwargs[name] = value
    try:
        missing = [k for k in family_required_kwargs(family) if schedule_kwargs.get(k) is None]
        limit = family_max_acceleration(family)
    except ValueError:
        return
    if missing:
        raise ValueError(f"mask_type={family!r} requires undersampling.{missing[0]}.")
    peak = surfaces.resolve("max_acceleration")
    if limit is not None and float(peak) > limit:
        raise ValueError(
            f"mask_type={family!r} supports at most R={limit:g}; "
            f"undersampling.max_acceleration={peak:g} is not realisable."
        )


def resolve_undersampling_kwargs(
    acceleration_config: Any = None,
    overrides: dict[str, Any] | None = None,
    *,
    phase_encode_axis: int | None = None,
) -> dict[str, Any]:
    """Resolve ``KSpaceUndersamplingProcess`` kwargs from an acceleration config.

    SSOT for "what undersampling process does this config actually build?".
    ``KSpaceColdDiffusionGenerator`` and
    ``scripts/ci/check_acceleration_ladder_realisable.py`` both call this, so the
    gate can no longer certify a ladder the runtime does not build. Before this
    existed the two re-derived the same kwargs independently with *different*
    defaults (``center_fraction`` 0.0325 vs the schema's 0.08,
    ``base_acceleration`` 1.0 vs 4.0), and the gate read raw YAML, so it never
    saw keys the schema drops (issue #550).

    A key declared on both ``acceleration_config`` and ``overrides`` (the
    generator's ``**kwargs``) must agree; one declaring surface supplies it, and
    neither falls back to the block's schema default, then the literal default.
    Declared means ``model_fields_set`` on a schema object and key presence on a
    mapping, and only ``None`` counts as unset: a declared ``mask_seed: 0`` or
    ``center_fraction: 0.0`` is honoured (issue #690).

    Args:
        acceleration_config: ``AccelerationConfigSchema``, its ``model_dump()``,
            or a raw mapping. ``None`` is treated as empty.
        overrides: Secondary source, typically the generator's ``model_kwargs``.
        phase_encode_axis: ``data.acquisition.phase_encode_axis`` for callers
            that hold the data block; the generator passes it in ``overrides``.

    Raises:
        ValueError: ``mask_direction`` is ``phase``/``readout`` and no axis is
            declared, or the axis or a sampling key is declared on both surfaces
            with different values.

    Returns:
        Keyword arguments for ``KSpaceUndersamplingProcess`` covering
        ``max_acceleration``, ``base_acceleration``, ``center_fraction``,
        ``min_center_fraction``, ``mask_type``, ``seed``, ``schedule_type``,
        ``schedule_kwargs``, ``enable_dynamic_mask`` and
        ``train_identity_rung``.
    """
    surfaces = SamplingSurfaces.read(acceleration_config, overrides)
    accel, over, one_owner = surfaces.block, surfaces.kwargs, surfaces.resolve

    nested_schedule_kwargs = accel.get("schedule_kwargs") or over.get("schedule_kwargs")
    schedule_kwargs: dict[str, Any] = dict(
        nested_schedule_kwargs or {"density_power": UNDECLARED_DENSITY_POWER}
    )

    # A dump always carries the schema's 2.0, so only ``model_fields_set`` tells a
    # declared ``density_power`` from the default. Undeclared, the literal above still
    # applies, so trained runs rebuild for predict and resume; the audit refuses it.
    declared_fields = getattr(acceleration_config, "model_fields_set", frozenset())
    undeclared = undeclared_density_power(acceleration_config, overrides)
    if undeclared is not None:
        logger.warning("[undersampling] %s", undeclared)
    if "density_power" in declared_fields:
        schema_density_power = accel["density_power"]
        # Look up the nested spelling only in what was ACTUALLY provided --
        # ``schedule_kwargs`` above may hold the ``{"density_power": 1.6}``
        # fallback rather than a real declaration, and comparing against that
        # literal would raise a false NN17 conflict for every arm that never
        # touched the nested spelling at all.
        nested_density_power = (
            nested_schedule_kwargs.get("density_power")
            if nested_schedule_kwargs is not None
            else None
        )
        if nested_density_power is not None and nested_density_power != schema_density_power:
            raise ValueError(
                "undersampling.density_power is declared twice with different "
                f"values: the schema field says {schema_density_power!r}, "
                "model.model_kwargs.schedule_kwargs.density_power says "
                f"{nested_density_power!r}. Declare it in one place (NN17)."
            )
        schedule_kwargs["density_power"] = schema_density_power

    # The curve exponent of ``power_law``/``polynomial``, forwarded on the same
    # declared-not-defaulted reading as ``density_power``; without it a declared
    # 0.5 is dropped and the ramp runs the accelerator's own 2.0.
    if "schedule_power" in declared_fields:
        schema_schedule_power = accel["schedule_power"]
        nested_schedule_power = (nested_schedule_kwargs or {}).get("schedule_power")
        if nested_schedule_power is not None and nested_schedule_power != schema_schedule_power:
            raise ValueError(
                "undersampling.schedule_power is declared twice with different "
                f"values: the schema field says {schema_schedule_power!r}, "
                "model.model_kwargs.schedule_kwargs.schedule_power says "
                f"{nested_schedule_power!r}. Declare it in one place (NN17)."
            )
        schedule_kwargs["schedule_power"] = schema_schedule_power

    family = surfaces.resolve("mask_type")
    _forward_family_knobs(surfaces, nested_schedule_kwargs, family, schedule_kwargs)

    # Without this the step schedule falls back to [1.0, max_acceleration], so
    # R(0)=1 is fully sampled and t=0 degenerates to the identity.
    accel_range = accel.get("acceleration_range")
    if accel_range is not None and "acceleration_range" not in schedule_kwargs:
        schedule_kwargs["acceleration_range"] = list(accel_range)

    resolved: dict[str, Any] = {
        "max_acceleration": one_owner("max_acceleration"),
        "base_acceleration": one_owner("base_acceleration"),
        "center_fraction": one_owner("center_fraction"),
        "min_center_fraction": one_owner("min_center_fraction"),
        "mask_type": one_owner("mask_type"),
        "seed": one_owner("seed"),
        "schedule_type": one_owner("schedule_type"),
        "schedule_kwargs": schedule_kwargs,
        "enable_dynamic_mask": bool(one_owner("enable_dynamic_mask")),
        "train_identity_rung": bool(one_owner("train_identity_rung")),
        # Nesting enforcement and the mask axis both used to stop here: the
        # accelerator knows how to honour them, but this resolver never forwarded
        # them, so `mask_direction` was inert (issue #948) and enforcement was
        # unreachable from YAML. Forwarded explicitly rather than by **kwargs, so
        # a typo in the block still fails at the schema.
        "enforce_nested": bool(one_owner("enforce_nested")),
        "nested_tolerance": float(one_owner("nested_tolerance")),
    }
    # Only forward the axis when one was actually declared. Passing None would be
    # mapped onto ``line_axis=None`` downstream, which the line-based
    # accelerators reject; absent means "keep the accelerator's own default".
    direction = one_owner("mask_direction")
    if direction is not None:
        resolved["mask_direction"] = direction
    # The dataset's phase-encode axis (``data.acquisition``) arrives from the
    # generator's kwargs or from a caller holding the data block; two sources
    # that disagree are one fact stated twice.
    axis = sampling_surfaces.resolve_sampling_field(
        phase_encode_axis, over.get("phase_encode_axis"), None, None, conflict=AXIS_CONFLICT
    )
    if axis is not None:
        resolved["phase_encode_axis"] = axis
    if direction is not None:
        # Resolved here only to raise at build: an absent axis under a
        # ``phase``/``readout`` mask names the measurement script (#2160).
        line_axis_for(direction, axis)
    return resolved
