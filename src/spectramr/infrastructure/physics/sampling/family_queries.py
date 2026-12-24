"""What a registered family reads, guarantees and nests by construction."""

from .accelerators.base import KSpaceAccelerator
from .kwarg_vocabulary import _accepted_accelerator_kwargs
from .registry import _ACCELERATOR_REGISTRY, _resolve_accelerator_cls

#: Block fields only some families read; forwarded when declared, and stamped into provenance.
FAMILY_KNOBS = ("pattern_path", "pf_fraction", "sigma_scaling")


def _family_cls(acceleration_type: str) -> type[KSpaceAccelerator]:
    from spectramr.infrastructure.physics.sampling_registry import SamplingPatternRegistry

    canonical = SamplingPatternRegistry.resolve(acceleration_type)
    return _resolve_accelerator_cls(_ACCELERATOR_REGISTRY[canonical], canonical)


def family_reads_kwarg(acceleration_type: str, name: str) -> bool:
    """Whether the family named ``acceleration_type`` names ``name`` as a construction kwarg.

    Read off the class signature, the same walk the unknown-kwarg gate uses, so there is no
    hand-kept list; a family that does not name it drops it in ``**kwargs``, inert.
    """
    return name in _accepted_accelerator_kwargs(_family_cls(acceleration_type))


def family_reads_line_axis(acceleration_type: str) -> bool:
    """Whether the family consumes a ``line_axis`` (``mask_direction`` reaches it so, #1082)."""
    return family_reads_kwarg(acceleration_type, "line_axis")


def family_reads_density_power(acceleration_type: str) -> bool:
    """Whether the family consumes ``density_power``."""
    return family_reads_kwarg(acceleration_type, "density_power")


def family_required_kwargs(acceleration_type: str) -> tuple[str, ...]:
    """Kwargs the family cannot draw without (``required_kwargs`` on its class)."""
    return tuple(_family_cls(acceleration_type).required_kwargs)


def family_max_acceleration(acceleration_type: str) -> float | None:
    """The highest R the family supports (``max_supported_acceleration``), or None for no limit."""
    return _family_cls(acceleration_type).max_supported_acceleration


def _class_core_kind(cls: type) -> str | None:
    if callable(getattr(cls, "guaranteed_core_points", None)):
        return "points"
    lines = getattr(cls, "guaranteed_core_lines", None)
    return None if lines in (None, KSpaceAccelerator.guaranteed_core_lines) else "lines"


def guaranteed_core_kind(acceleration_type: str, *, floor_declared: bool = True) -> str | None:
    """Which guaranteed core the family named ``acceleration_type`` declares, or None.

    ``"lines"`` when its class overrides ``guaranteed_core_lines``, ``"points"`` when it
    defines ``guaranteed_core_points`` (a 2-D core), None when it declares neither. A
    family with ``core_needs_floor`` declares its core only under a declared
    ``min_center_fraction``; pass ``floor_declared`` for such an arm. A built accelerator
    is asked through :func:`accelerator_core_kind`, which reads its floor itself.
    """
    cls = _family_cls(acceleration_type)
    if cls.core_needs_floor and not floor_declared:
        return None
    return _class_core_kind(cls)


def accelerator_core_kind(accelerator: KSpaceAccelerator) -> str | None:
    """:func:`guaranteed_core_kind` of a built accelerator: the core plane and budget read it."""
    if type(accelerator).core_needs_floor and accelerator.min_center_fraction is None:
        return None
    return _class_core_kind(type(accelerator))


def family_nests_by_construction(acceleration_type: str) -> bool:
    """Whether the family named ``acceleration_type`` nests its cascade without ``enforce_nested``.

    Declared on the accelerator class (``nested_by_construction``), so there is no hand-kept list.
    """
    return _family_cls(acceleration_type).nested_by_construction
