"""Option checks of a declared ``resize`` entry (``data.processing.transforms``).

Each refusal is named; an entry that passes is built by the plane's ``Resize``. The table
:data:`DECLARED_CHECKS` is the seam any declared transform may use to validate its entry.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from spectramr.data.plane_spec.spatial_names import parse_interpolation
from spectramr.data.signal_domain import is_complex_kspace_input

#: The options a declared resize takes; ``p``, ``include`` and the rest are not served.
RESIZE_OPTIONS = frozenset({"target_shape", "image_interpolation", "label_interpolation"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_resize(kwargs: Mapping[str, Any], config: Any) -> None:
    """Raise ``ValueError`` naming the refusal when the declared entry cannot be served.

    Refusals: missing_target_shape, bad_target_shape_type, nonpositive_target_extent,
    unsupported_option, unknown_interpolation, complex_kspace_input, declared_twice.
    """
    unsupported = sorted(set(kwargs) - RESIZE_OPTIONS)
    if unsupported:
        raise ValueError(
            f"resize [unsupported_option]: {unsupported}; it takes {sorted(RESIZE_OPTIONS)}."
        )
    if "target_shape" not in kwargs:
        raise ValueError("resize [missing_target_shape]: declare target_shape (int or 3 ints).")
    shape = kwargs["target_shape"]
    extents = (
        [shape] if _is_int(shape) else list(shape) if isinstance(shape, (list, tuple)) else None
    )
    if extents is None or not all(_is_int(e) for e in extents) or len(extents) not in (1, 3):
        raise ValueError(
            f"resize [bad_target_shape_type]: target_shape must be an int or 3 ints, got {shape!r}."
        )
    if any(e == 0 or e < -1 for e in extents):
        raise ValueError(
            f"resize [nonpositive_target_extent]: extents are positive or -1, got {shape!r}."
        )
    for key in ("image_interpolation", "label_interpolation"):
        if key in kwargs:
            try:
                parse_interpolation(kwargs[key])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"resize [unknown_interpolation]: {key}: {exc}") from None
    plan = config.coil_plan
    if is_complex_kspace_input(
        config.dataset_type,
        plan.mode,
        coil_combine_pending=plan.combine_after_mask,
        declared_output=config.output_domain,
    ):
        raise ValueError(
            "resize [complex_kspace_input]: interpolating complex k-space destroys its phase."
        )
    if sum(name == "resize" for name, _ in config.extra_transforms) > 1:
        raise ValueError("resize [declared_twice]: declare resize once.")


#: Declared name -> check of its kwargs; run before the transform is built.
DECLARED_CHECKS: dict[str, Callable[[Mapping[str, Any], Any], None]] = {"resize": check_resize}

__all__ = ["DECLARED_CHECKS", "RESIZE_OPTIONS", "check_resize"]
