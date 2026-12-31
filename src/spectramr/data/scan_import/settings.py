"""What a raw scan needs to know about the arm it is served to.

``spectramr serve`` and ``spectramr infer`` settle the readout with the same two functions; ``knob``
names the setting the caller read ``requested`` from.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from spectramr.data.scan_import.convert import ImportOptions


def declared_contrast(config: Any) -> str | None:
    """``data.scan_import.contrast``, or the arm's only contrast; None where the file name says.

    Raises:
        ValueError: ``data.scan_import.contrast`` is not one of ``data.pairing.contrasts``.
    """
    declared = list(config.data.pairing.contrasts or [])
    requested = config.data.scan_import.contrast
    if requested is not None and requested not in declared:
        raise ValueError(
            f"data.scan_import.contrast: {requested!r} is not one of the arm's "
            f"data.pairing.contrasts {declared}"
        )
    return requested or (declared[0] if len(declared) == 1 else None)


def settled_readout_axis(config: Any, requested: str | None, knob: str) -> str:
    """Whether the arm's readout is the ``first`` or ``last`` spatial axis.

    ``data.acquisition.phase_encode_axis`` decides it where the arm declares it.

    Raises:
        ValueError: neither the arm nor ``knob`` says, or the two disagree.
    """
    acquisition = config.data.acquisition
    if acquisition is None:
        if requested is None:
            raise ValueError(
                f"the arm declares no data.acquisition.phase_encode_axis, so give {knob} "
                "{first,last}: the readout axis of the arm's training k-space"
            )
        return requested
    declared = "first" if acquisition.phase_encode_axis == -1 else "last"
    if requested not in (None, declared):
        raise ValueError(
            f"{knob} {requested} contradicts data.acquisition.phase_encode_axis "
            f"{acquisition.phase_encode_axis}, which puts the readout {declared}"
        )
    return declared


def settled_oversampling(config: Any, requested: str | None, knob: str) -> str | None:
    """``remove``, ``keep``, or None where nothing says and an oversampled scan is refused.

    An arm with ``data.processing.image_domain_crop_or_pad`` crops raw k-space in its own loader,
    so it is served the scan as acquired.

    Raises:
        ValueError: ``knob`` says ``remove`` for such an arm.
    """
    size = config.data.processing.image_domain_crop_or_pad
    if size is None:
        return requested
    if requested == "remove":
        raise ValueError(
            f"{knob} remove contradicts data.processing."
            f"image_domain_crop_or_pad={list(size)}, by which the arm's loader crops the raw scan"
        )
    return "keep"


def import_options(config: Any, *, kspace: bool) -> ImportOptions:
    """``data.scan_import`` as the converter reads it, the readout settled when ``kspace``."""
    block = config.data.scan_import
    if not kspace:
        return ImportOptions(volumes=block.volumes)
    at = "data.scan_import."
    return ImportOptions(
        volumes=block.volumes,
        readout_axis=settled_readout_axis(config, block.readout_axis, at + "readout_axis:"),
        readout_oversampling=settled_oversampling(
            config, block.readout_oversampling, at + "readout_oversampling:"
        ),
        line_order=block.line_order,
    )


def refused_settings(config: Any) -> list[tuple[str, str]]:
    """``(yaml key, message)`` of each ``data.scan_import`` value inference on a raw file would refuse.

    A value left unset is no defect: only a raw file asks for it.
    """
    block, at, out = config.data.scan_import, "data.scan_import.", []
    checks: dict[str, Callable[[], Any]] = {
        "contrast": lambda: declared_contrast(config),
        "readout_axis": lambda: settled_readout_axis(
            config, block.readout_axis, f"{at}readout_axis:"
        ),
        "readout_oversampling": lambda: settled_oversampling(
            config, block.readout_oversampling, f"{at}readout_oversampling:"
        ),
    }
    for name, check in checks.items():
        if getattr(block, name) is None:
            continue
        try:
            check()
        except ValueError as error:
            out.append((at + name, str(error)))
    return out


__all__ = [
    "declared_contrast",
    "import_options",
    "refused_settings",
    "settled_oversampling",
    "settled_readout_axis",
]
