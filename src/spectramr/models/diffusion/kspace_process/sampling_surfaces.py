"""The sampling field table and the surfaces a field may be declared on."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any


def _as_mapping(source: Any) -> dict[str, Any]:
    """Normalise an acceleration config to a plain mapping.

    ``model_builder`` hands the generator a live ``AccelerationConfigSchema``
    while ``construct_generator`` hands it a ``model_dump()`` of the same object, and
    tests/scripts pass raw dicts. All three must read identically; a pydantic
    model has no ``.get``, so without this the object path is an AttributeError
    waiting on whichever call site skips the factory.
    """
    if source is None:
        return {}
    if hasattr(source, "model_dump"):
        return dict(source.model_dump())
    if isinstance(source, dict):
        return dict(source)
    return dict(getattr(source, "__dict__", {}) or {})


def _first_declared(*values: Any, default: Any = None) -> Any:
    """Return the first value that is not ``None``, else ``default``.

    Presence, not truthiness: ``0`` and ``0.0`` are legal seeds and fractions,
    and an ``or`` chain silently replaced them with the fallback (issue #690).
    """
    for value in values:
        if value is not None:
            return value
    return default


def _plain(value: Any) -> Any:
    """Unwrap a ``str``-mixin enum to its value.

    ``AccelerationSchedule`` is a ``(str, Enum)``, so ``str(AccelerationSchedule
    .STEP)`` is ``'AccelerationSchedule.STEP'``, not ``'step'``. Every consumer
    downstream compares against the lowercase value.
    """
    return getattr(value, "value", value)


#: The ``density_power`` the resolver applies to a block that declares none: what every
#: k-space arm ran before the declaration was required. The schema default is 2.0.
UNDECLARED_DENSITY_POWER = 1.6


def _declared_keys(acceleration_config: Any, accel: Mapping[str, Any]) -> frozenset[str]:
    """``model_fields_set`` on a schema object, key presence on a mapping."""
    fields_set = getattr(acceleration_config, "model_fields_set", None)
    return frozenset(accel) if fields_set is None else frozenset(fields_set)


def _mask_family(acceleration_config: Any, overrides: Mapping[str, Any] | None) -> Any:
    """The ``mask_type`` :func:`resolve_undersampling_kwargs` resolves for this block."""
    return SamplingSurfaces.read(acceleration_config, dict(overrides or {})).resolve("mask_type")


def undeclared_density_power(
    acceleration_config: Any = None,
    overrides: Mapping[str, Any] | None = None,
    *,
    block_path: str = "undersampling",
) -> str | None:
    """Why the resolver would apply :data:`UNDECLARED_DENSITY_POWER`, or None when declared.

    Declared means the schema field is in ``model_fields_set`` or a nested
    ``schedule_kwargs`` is given. A mapping (a ``model_dump()``) cannot tell a
    declaration from the 2.0 default, so it counts as undeclared. A family that does not
    read ``density_power`` (``family_reads_density_power``) needs no declaration. The audit
    witness ``undersampling_density_power_declared`` refuses on this message.
    """
    if "density_power" in getattr(acceleration_config, "model_fields_set", frozenset()):
        return None
    if _as_mapping(acceleration_config).get("schedule_kwargs") or (overrides or {}).get(
        "schedule_kwargs"
    ):
        return None
    from spectramr.infrastructure.physics.sampling import family_reads_density_power

    try:
        reads = family_reads_density_power(_mask_family(acceleration_config, overrides))
    except ValueError:
        reads = True  # an unknown family is refused at build; keep the declaration finding
    if not reads:
        return None
    return (
        f"{block_path}.density_power is not declared, so the mask process runs the "
        f"resolver's {UNDECLARED_DENSITY_POWER} while the schema default and the "
        f"resolved_config dump say 2.0. Declare `density_power: {UNDECLARED_DENSITY_POWER}` "
        f"under `{block_path}:` to keep the value this arm has run, or the value it means."
    )


#: Every sampling fact both surfaces may declare: resolved key -> (block field, kwargs key,
#: literal default). The literal fires only when neither surface declares the fact and the
#: block carries no value of its own.
SAMPLING_FIELDS: dict[str, tuple[str, str, Any]] = {
    "max_acceleration": ("max_acceleration", "max_acceleration", 32.0),
    "base_acceleration": ("base_acceleration", "base_acceleration", 1.0),
    "center_fraction": ("center_fraction", "center_fraction", 0.0325),
    "min_center_fraction": ("min_center_fraction", "min_center_fraction", None),
    "mask_type": ("acceleration_type", "acceleration_type", "variable_density"),
    "seed": ("mask_seed", "seed", 42),
    "schedule_type": ("schedule_type", "schedule_type", "power_law"),
    "enable_dynamic_mask": ("enable_dynamic_mask", "enable_dynamic_mask", False),
    "train_identity_rung": ("train_identity_rung", "train_identity_rung", False),
    "enforce_nested": ("enforce_nested", "enforce_nested", False),
    "nested_tolerance": ("nested_tolerance", "nested_tolerance", 0.5),
    "mask_direction": ("mask_direction", "mask_direction", None),
}


#: Every generator kwarg a sampling fact is read from: each fact's kwargs key, the nested
#: schedule and the phase-encode axis.
SAMPLING_KWARG_KEYS: tuple[str, ...] = (
    *(over_key for _field, over_key, _default in SAMPLING_FIELDS.values()),
    "schedule_kwargs",
    "phase_encode_axis",
)


def sampling_kwargs(overrides: Mapping[str, Any] | None) -> dict[str, Any]:
    """The sampling keys ``overrides`` declares, read by name (the kwargs read-set gate sees them)."""
    kw = overrides or {}
    return {key: kw[key] for key in SAMPLING_KWARG_KEYS if key in kw}


def resolve_sampling_field(
    block: Any, kwargs: Any, schema_value: Any, default: Any, *, conflict: str
) -> Any:
    """One sampling fact from its two declaring surfaces (``verification/bend`` C4).

    ``block`` and ``kwargs`` are what each surface declares (``None`` when it declares
    nothing). Two declarations must agree; one declaration is built; with none, the
    block's own (schema default) value, then ``default``.

    Raises:
        ValueError: Both surfaces declare the fact with different values; ``conflict``
            is the message, formatted with ``block`` and ``kwargs``.
    """
    if block is not None and kwargs is not None and block != kwargs:
        raise ValueError(conflict.format(block=block, kwargs=kwargs))
    return _first_declared(block, kwargs, schema_value, default=default)


@dataclasses.dataclass(frozen=True)
class SamplingSurfaces:
    """The acceleration block and the generator kwargs, read once for every sampling fact.

    Declared means ``model_fields_set`` on a schema object and key presence on a
    mapping; only ``None`` counts as unset.
    """

    block: dict[str, Any]
    kwargs: dict[str, Any]
    declared: frozenset[str]

    @classmethod
    def read(cls, acceleration_config: Any, overrides: dict[str, Any] | None) -> SamplingSurfaces:
        block = _as_mapping(acceleration_config)
        return cls(block, sampling_kwargs(overrides), _declared_keys(acceleration_config, block))

    def of(self, key: str) -> tuple[Any, Any, Any]:
        """``(block declaration, kwargs declaration, block value)`` of the resolved ``key``."""
        field, over_key, _ = SAMPLING_FIELDS[key]
        mine = _plain(self.block.get(field)) if field in self.declared else None
        return mine, self.kwargs.get(over_key), _plain(self.block.get(field))

    def resolve(self, key: str) -> Any:
        field, over_key, default = SAMPLING_FIELDS[key]
        return resolve_sampling_field(
            *self.of(key),
            default,
            conflict=(
                f"undersampling.{field}={{block!r}} and model.model_kwargs.{over_key}={{kwargs!r}} "
                "declare the same sampling fact with different values. Declare it once (NN17)."
            ),
        )
