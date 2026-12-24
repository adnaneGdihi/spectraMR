"""Registry for cold-diffusion forward processes.

The generator used to name ``KSpaceUndersamplingProcess`` at its construction
site, which made the acquisition model a property of the class rather than of
the config. A second acquisition -- golden-angle spokes -- turns that into a
choice, and non-negotiable 6 makes the choice a registry lookup rather than a
branch on a string.

Unknown names raise (non-negotiable 3): an acquisition model that silently fell
back to Cartesian masking would train, converge and report success while
degrading the data by a process the arm did not ask for.

**This module is the one owner of the name-to-class mapping** and states it
below, rather than collecting decorator side effects. A decorator registry is
recoverable only while its modules are unimported: once Python has cached them,
a registry that lost an entry cannot rebuild it, because re-importing re-runs no
decorator. Naming the members here makes population a pure function of this
file.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = [
    "DEFAULT_PROCESS_TYPE",
    "FORWARD_PROCESS_REGISTRY",
    "build_forward_process",
    "list_forward_processes",
    "off_grid_forced_kwargs",
    "process_params_model",
]

#: Config-facing name -> the module path and class that implements it. Imports
#: are deferred to keep this module free of a cycle with the two it names.
_MEMBERS: dict[str, tuple[str, str, str]] = {
    "cartesian_mask": (
        "spectramr.models.diffusion.kspace_process",
        "KSpaceUndersamplingProcess",
        "CartesianMaskParams",
    ),
    "golden_angle_spokes": (
        "spectramr.models.diffusion.noncartesian_spoke_process",
        "NonCartesianSpokeProcess",
        "GoldenAngleSpokesParams",
    ),
    "golden_angle_spiral": (
        "spectramr.models.diffusion.noncartesian_spiral_process",
        "NonCartesianSpiralProcess",
        "GoldenAngleSpiralParams",
    ),
}

FORWARD_PROCESS_REGISTRY: dict[str, type] = {}


def _populate() -> None:
    """Resolve every member, filling any entry that is absent.

    Idempotent and recoverable: it repairs a partially-filled registry instead
    of short-circuiting on the first entry, which is the failure
    ``.claude/rules/registries.md`` records for the model registry.
    """
    import importlib

    for name, (module_path, class_name, _params) in _MEMBERS.items():
        if name in FORWARD_PROCESS_REGISTRY:
            continue
        FORWARD_PROCESS_REGISTRY[name] = getattr(importlib.import_module(module_path), class_name)


def list_forward_processes() -> list[str]:
    """Names an arm may declare, for error messages and the audit."""
    _populate()
    return sorted(FORWARD_PROCESS_REGISTRY)


def build_forward_process(name: str, **kwargs: Any) -> Any:
    """Resolve and construct a forward process, raising on an unknown name."""
    _populate()
    try:
        cls = FORWARD_PROCESS_REGISTRY[str(name)]
    except KeyError as exc:
        raise ValueError(
            f"Unknown process type {name!r}. Registered: "
            f"{', '.join(sorted(FORWARD_PROCESS_REGISTRY))}."
        ) from exc
    return cls(**kwargs)


#: The process an arm builds when it declares none.
DEFAULT_PROCESS_TYPE = "cartesian_mask"


def process_params_model(name: str) -> type:
    """The params model of the process registered as ``name``; raises on an unknown name."""
    from spectramr.models.diffusion import forward_process_params as params

    try:
        return getattr(params, _MEMBERS[str(name)][2])
    except KeyError as exc:
        raise ValueError(
            f"Unknown process type {name!r}. Registered: {', '.join(sorted(_MEMBERS))}."
        ) from exc


def off_grid_forced_kwargs(
    process_type: str, model_kwargs: Mapping[str, Any], *, kspace_log_scaled: bool
) -> dict[str, Any]:
    """The run's facts an off-grid process is built with beyond the undersampling block.

    Empty for the Cartesian process. An off-grid trajectory is built for one matrix size, so
    a missing one is a config error at build (non-negotiable 3).
    """
    if process_type == DEFAULT_PROCESS_TYPE:
        return {}
    declared = (
        model_kwargs.get("im_size") or model_kwargs.get("img_size") or model_kwargs.get("image_size")
    )
    if declared is None:
        raise ValueError(
            f"process.type={process_type!r} builds an off-grid trajectory and needs "
            "the matrix size; declare im_size in model.model_kwargs."
        )
    im_size = (int(declared), int(declared)) if isinstance(declared, int) else tuple(declared)
    # A NUFFT does not commute with log1p compression, so the process must know (#2341).
    return {"im_size": im_size, "kspace_log_scaled": bool(kspace_log_scaled)}
