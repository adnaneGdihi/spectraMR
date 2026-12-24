"""The undersampling fact: what each surface declares for every discrete sampling fact.

Read through the functions the k-space cold-diffusion build runs: the generator kwargs
from ``resolve_generator_kwargs``, the two surfaces from ``SamplingSurfaces.read`` and
the built value from ``resolve_undersampling_kwargs``. The proven rule
(``construct/undersampling_resolution``) decides from the surfaces; the built value is
kept beside it so the differential test can bind the two.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["DISCRETE_KEYS", "UndersamplingFact", "undersampling_fact"]

#: The discrete sampling facts the law set is proved for, as resolved-kwarg keys.
DISCRETE_KEYS = ("mask_type", "schedule_type", "mask_direction", "enforce_nested")
AXIS = "phase_encode_axis"

Surface = tuple[str, Any, Any, Any, Any]


@dataclass(frozen=True)
class UndersamplingFact:
    """One arm's sampling surfaces and what the resolver built from them.

    ``surfaces`` holds ``(key, block, kwargs, block value, literal default)`` per
    discrete fact, the phase-encode axis last; ``None`` for ``block``/``kwargs`` means
    that surface declares nothing. ``built`` maps each key to the resolved value
    (``None`` when the key is omitted), or is ``None`` when the resolver refused with
    ``refusal``. ``family`` and ``has_core`` describe the built mask family; ``has_core`` is True when
    it declares any guaranteed core (``guaranteed_core_kind``), lines or points.
    """

    surfaces: tuple[Surface, ...]
    built: tuple[tuple[str, Any], ...] | None
    refusal: str | None = None
    family: str | None = None
    has_core: bool | None = None
    errors: tuple[tuple[str, str], ...] = ()
    sources: tuple[str, ...] = (
        "generator_kwargs.resolve_generator_kwargs",
        "kspace_process.SamplingSurfaces.read",
        "kspace_process.resolve_undersampling_kwargs",
        "SamplingPatternRegistry.resolve",
        "sampling.guaranteed_core_kind",
    )

    def surface(self, key: str) -> Surface:
        return next(s for s in self.surfaces if s[0] == key)


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def read_surfaces(accel: Any, kwargs: dict[str, Any], axis: Any) -> tuple[Surface, ...]:
    """The surfaces of every discrete fact, as the generator hands them to the resolver."""
    from spectramr.models.diffusion.kspace_process import SAMPLING_FIELDS, SamplingSurfaces

    read = SamplingSurfaces.read(accel, kwargs)
    rows = [(k, *read.of(k), SAMPLING_FIELDS[k][2]) for k in DISCRETE_KEYS]
    return (*rows, (AXIS, axis, read.kwargs.get(AXIS), None, None))


def undersampling_fact(settings: Any) -> UndersamplingFact | None:
    """The fact for a ``kspace_cold_diffusion`` arm; ``None`` for any other model."""
    from spectramr.infrastructure.builders.generator_kwargs import resolve_generator_kwargs
    from spectramr.infrastructure.physics.sampling import guaranteed_core_kind
    from spectramr.infrastructure.physics.sampling_registry import SamplingPatternRegistry
    from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs
    from spectramr.models.registry import get_model_class

    model_type = getattr(getattr(settings, "model", None), "model_type", None)
    if model_type != "kspace_cold_diffusion":
        return None
    try:
        kwargs = dict(resolve_generator_kwargs(settings, model_cls=get_model_class(model_type)))
    except Exception as exc:  # observe-only: the build raises it itself
        return UndersamplingFact((), None, errors=(("generator_kwargs", _error(exc)),))
    # The generator takes both as named parameters, so neither reaches the resolver's kwargs.
    axis = kwargs.pop(AXIS, None)
    accel = kwargs.pop("acceleration_config", None) or {}
    surfaces = read_surfaces(accel, kwargs, axis)
    try:
        resolved = resolve_undersampling_kwargs(accel, kwargs, phase_encode_axis=axis)
    except ValueError as exc:
        return UndersamplingFact(surfaces, None, refusal=str(exc))
    built = tuple((k, resolved.get(k)) for k in (*DISCRETE_KEYS, AXIS))
    errors: list[tuple[str, str]] = []
    family = has_core = None
    try:
        family = SamplingPatternRegistry.resolve(resolved["mask_type"])
        floor = resolved.get("min_center_fraction") is not None
        has_core = guaranteed_core_kind(family, floor_declared=floor) is not None
    except Exception as exc:
        errors.append(("family", _error(exc)))
    return UndersamplingFact(surfaces, built, None, family, has_core, tuple(errors))
