"""What ``item: saturation`` and ``item: quantity`` do not serve as k-space (``data.domain.output: kspace``)."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_coils import coil_counts_differ

__all__ = ["saturation_defects"]


def saturation_defects(data: Any) -> list[tuple[str, str]]:
    """``(yaml key, message)`` for a target that is not the k-space of the images."""
    twin = data.scanner_twin
    if (row := twin.saturation or twin.quantity) is None or not data.domain.output.serves_kspace:
        return []
    out = []
    if row.target != "series":
        key = f"data.scanner_twin.{twin.item}.target"
        out.append(
            (key, f"{key}: {row.target} is a map and needs data.domain.output: image; "
             "the k-space output serves target: series.")
        )  # fmt: skip
    if "receive_bias" in (twin.corrects or ()):
        key = "data.scanner_twin.corrects"
        out.append(
            (key, f"{key}: receive_bias needs data.domain.output: image: the measured k-space holds "
             "the shading, so data consistency would put it back.")
        )  # fmt: skip
    if coil_counts_differ(twin):
        key = "data.scanner_twin.scanners"
        out.append(
            (key, f"{key}: item: {twin.item} with data.domain.output: kspace needs data.scanner_twin.n_coils on every scanner.")
        )  # fmt: skip
    return out
