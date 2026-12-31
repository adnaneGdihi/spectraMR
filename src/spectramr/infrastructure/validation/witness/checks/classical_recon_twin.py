"""What a ``classical_recon`` arm on a simulated saturation series must declare.

The loader draws the lines of each image and serves the coil maps, so the rules about stores and masking
transforms do not apply to it. Its images are rows of the batch: ``joint_images`` gives a method that
solves frames together its axis.
"""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.solver_seats.masks import DrawnMask, mask_defects

__all__ = ["twin_series_defects"]

#: The twin's names of its line patterns, as the loader masks name them.
_PATTERNS = {"random": "random_cartesian", "equispaced": "equispaced"}


def twin_series_defects(settings: Any, meta: dict[str, Any]) -> list[tuple[str, str]] | None:
    """The defects of an arm on ``data.scanner_twin`` ``item: saturation`` or ``quantity`` as
    k-space, ``None`` for another loader."""
    data = settings.data
    if data.dataset_type != "scanner_twin" or data.domain.output != "kspace":
        return None
    twin = data.scanner_twin
    if (held := twin.saturation or twin.quantity) is None:
        return None
    name, coils = meta["name"], twin.n_coils
    out: list[tuple[str, str]] = []
    joint = (settings.model.model_kwargs or {}).get("joint_images")
    if meta["coupled"] == ["frame"] and joint is None:
        images = held.scan.images
        message = f"{name} solves the images of a scan together: set joint_images: {images}."
        out.append(("model.model_kwargs.joint_images", message))
    elif other := sorted(set(meta["coupled"]) - {"frame"}):
        message = f"{name} solves {other} together, which this series does not have."
        out.append(("model.model_kwargs.method", message))
    if settings.model.model_domain != "kspace":
        message = f"{name} reads k-space: set model.model_domain: kspace."
        out.append(("model.model_domain", message))
    if settings.model.in_channels != 2 * coils:
        message = f"data.scanner_twin.n_coils: {coils} gives {2 * coils} real/imag channels."
        out.append(("model.in_channels", message))
    for key, scanner in twin.scanners.items():
        draw = scanner.draw
        acceleration = max((draw and draw.acceleration) or [scanner.acceleration])
        masks = [
            DrawnMask(
                f"data.scanner_twin.scanners.{key}",
                _PATTERNS[pattern],
                acceleration,
                scanner.center_fraction,
                "line_pattern",
                "acceleration",
            )
            for pattern in (draw and draw.line_pattern) or [scanner.line_pattern]
            if acceleration > 1
        ]
        out += mask_defects(masks, meta, scanner.n_coils or coils)
    return out
