"""The accelerator registry: family names to classes, and the class behind an entry."""

import importlib
from typing import Any, cast

from .accelerators.base import KSpaceAccelerator
from .accelerators.native_lines import (
    DensityNestedKSpaceAccelerator,
    PartialFourierKSpaceAccelerator,
    UniformCartesianKSpaceAccelerator,
    VDCartesian1DAccelerator,
)
from .accelerators.native_planar import (
    FractionalVariableDensityAccelerator,
    LearnedPatternAccelerator,
    LinearKSpaceAccelerator,
    LowPassAccelerator,
    NestedKSpaceAccelerator,
    RandomCartesianKSpaceAccelerator,
    VariableDensityKSpaceAccelerator,
    VDCartesian2DGaussianAccelerator,
    VDCartesianCAVAAccelerator,
)
from .accelerators.native_sweeps import (
    MultiMaskAccelerator,
    PoissonDiskKSpaceAccelerator,
    RadialKSpaceAccelerator,
    SpiralKSpaceAccelerator,
)


def _resolve_accelerator_cls(registry_entry: Any, acceleration_type: str) -> type:
    """The concrete class behind a registry entry: direct, ``{"class": ...}`` or import path.

    Single owner deliberately. :class:`ColdDiffusionAccelerator` resolves a class to
    construct and :func:`_accelerator_kwarg_vocabulary` resolves all of them to read
    their signatures; a second copy of this walk is the duplicate-resolver defect that
    the kwarg check below exists to catch a symptom of.
    """
    cls_ref = registry_entry["class"] if isinstance(registry_entry, dict) else registry_entry

    if isinstance(cls_ref, str):
        module_path, class_name = cls_ref.rsplit(".", 1)
        cls_ref = getattr(importlib.import_module(module_path), class_name)

    if cls_ref is None:
        raise ValueError(f"Could not resolve class for {acceleration_type}")
    return cast(type, cls_ref)


_ACCELERATOR_REGISTRY: dict[str, type[KSpaceAccelerator] | dict[str, Any]] = {
    "nested": NestedKSpaceAccelerator,
    # Nested by construction AND incoherent -- see the class docstring for why
    # the deterministic-ranking families are only the former.
    "density_nested": DensityNestedKSpaceAccelerator,
    "linear": LinearKSpaceAccelerator,
    "radial": RadialKSpaceAccelerator,
    "variable_density": VariableDensityKSpaceAccelerator,
    "fractional_variable_density": FractionalVariableDensityAccelerator,
    "spiral": SpiralKSpaceAccelerator,
    "golden_angle": RadialKSpaceAccelerator,
    "random_cartesian": RandomCartesianKSpaceAccelerator,
    "poisson_disk": PoissonDiskKSpaceAccelerator,
    # New types from audit file
    "uniform_cartesian": UniformCartesianKSpaceAccelerator,
    "partial_fourier": PartialFourierKSpaceAccelerator,
    "variable_density_1d": VDCartesian1DAccelerator,
    "variable_density_2d_gaussian": VDCartesian2DGaussianAccelerator,
    "variable_density_cava": VDCartesianCAVAAccelerator,
    "learned_pattern": {"class": LearnedPatternAccelerator, "params": {}},
    "multi_mask": MultiMaskAccelerator,
    "equispaced": UniformCartesianKSpaceAccelerator,
    # A shrinking centred low-pass disc.
    "low_pass": LowPassAccelerator,
}


SUPPORTED_ACCELERATION_TYPES: tuple[str, ...] = tuple(
    sorted(_ACCELERATOR_REGISTRY),
)
