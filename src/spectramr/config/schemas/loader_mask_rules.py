"""Whether the loader builds the Cartesian line mask: one predicate for the config and the loader.

The config layer refuses a knob that needs the loader's mask (``data.coils.keep_measurement``)
at load, and the data layer decides whether to mount :class:`PhysicsInformedMasking`; both read
these two functions, so the audit and the loader cannot disagree about which arms are masked.
"""

from __future__ import annotations

from typing import Any

__all__ = ["loader_builds_line_mask", "loader_draws_line_mask", "loader_masks_lines"]


def loader_masks_lines(acceleration: float) -> bool:
    """Whether the loader undersamples with ``PhysicsInformedMasking``.

    At ``undersampling.base_acceleration`` 1 the loader passes k-space through
    unmasked and the training strategy does all masking, so the loader reads no
    ``mask_direction``. The audit asks the same question (#1082).
    """
    return acceleration != 1


def loader_builds_line_mask(
    acceleration: float, trajectory_type: str | None, digital_twin_on: bool
) -> bool:
    """Whether the loader builds a Cartesian ``PhysicsInformedMasking`` for an arm.

    Mirrors ``physics_stage._build_physics_transform``: the digital twin
    takes the physics slot, a non-Cartesian or absent trajectory builds no such
    mask, and base 1 passes k-space through.
    """
    return (
        (not digital_twin_on)
        and trajectory_type == "cartesian"
        and loader_masks_lines(acceleration)
    )


def loader_draws_line_mask(settings: Any) -> bool:
    """:func:`loader_builds_line_mask` read off a run's settings, as the builder reads them."""
    block = getattr(settings, "undersampling", None)
    if block is None:
        return False
    twin = getattr(getattr(settings, "physics", None), "digital_twin", None)
    return loader_builds_line_mask(
        float(block.base_acceleration),
        getattr(getattr(settings, "data", None), "trajectory", None),
        bool(getattr(twin, "apply_as_transform", False)),
    )
