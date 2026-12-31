"""The axis the lines of simulated scans step along, against what the data block and the real side
of a mixed run declare."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.mixed import PAIRED_ROUTE, real_data_config

__all__ = ["declared_line_axis", "line_axis_defects"]


def declared_line_axis(data: Any) -> int | None:
    """``data.acquisition.phase_encode_axis``, or None where ``data`` declares none."""
    return None if data.acquisition is None else data.acquisition.phase_encode_axis


def line_axis_defects(data: Any, scale_declared: bool) -> list[tuple[str, str]]:
    """``(yaml key, message)`` for each declaration that disagrees with
    ``data.scanner_twin.phase_encode_axis``. With a declared scale, the check of the scale owns
    the block's own axis."""
    simulated, key, out = (
        data.scanner_twin.phase_encode_axis,
        "data.acquisition.phase_encode_axis",
        [],
    )
    own = declared_line_axis(data)
    if not scale_declared and own not in (None, simulated):
        out.append(
            (key, f"{key} is {own}, and data.scanner_twin.phase_encode_axis is {simulated}.")
        )
    mixed = data.mixed
    if mixed is None or mixed.real is None or mixed.allow_different_line_axes:
        return out
    if (side := real_data_config(data)).dataset_type == PAIRED_ROUTE:  # images: no lines to compare
        return out
    real = declared_line_axis(side)
    if real != simulated:
        name = "data.scanner_twin.phase_encode_axis"
        out.append(
            (name, f"{name} is {simulated}, and the real scans of data.mixed declare {real}: the "
                   "sides would alias in different directions. Set it to the axis of the real scans, "
                   "or allow it with data.mixed.allow_different_line_axes: true.")
        )  # fmt: skip
    return out
