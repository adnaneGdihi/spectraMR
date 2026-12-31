"""The velocity encoding of ``item: phase_contrast``: read from ``data.phase_contrast``, its owner."""

from __future__ import annotations

from typing import Any, NamedTuple

__all__ = ["VelocityEncoding", "velocity_defects", "velocity_encoding"]


class VelocityEncoding(NamedTuple):
    venc_m_s: float
    scheme: str
    #: Encoded directions, in the order of the encodings after the reference.
    axes: tuple[str, ...]


def velocity_encoding(data: Any) -> VelocityEncoding | None:
    """The encoding of a phase-contrast item; None for every other kind."""
    if data.scanner_twin.phase_contrast is None:
        return None
    pc = data.phase_contrast
    one = pc.encoding_scheme == "two_point"
    axes = (data.scanner_twin.phase_contrast.axis,) if one else ("x", "y", "z")
    return VelocityEncoding(float(pc.venc), pc.encoding_scheme, axes)


def velocity_defects(data: Any) -> list[tuple[str, str]]:
    """``(yaml key, message)`` where the two blocks do not state one scan."""
    pc, row = data.phase_contrast, data.scanner_twin.phase_contrast
    key = "data.phase_contrast.enabled"
    if row is None:
        read = "scanner_twin reads data.phase_contrast for item: phase_contrast alone"
        return [(key, f"{read}: unset {key}.")] if pc.enabled else []
    if not pc.enabled:
        why = "item: phase_contrast takes venc and encoding_scheme from data.phase_contrast"
        return [(key, f"{why}: set {key}: true.")]
    out = []
    block = "data.scanner_twin.phase_contrast"
    if pc.encoding_scheme != "two_point":
        if row.axis != "z":
            key = f"{block}.axis"
            out.append(
                (key, f"{key} is read with encoding_scheme: two_point; the scan encodes all.")
            )
        if row.reference == "opposite":
            key = f"{block}.reference"
            out.append(
                (key, f"{key}: opposite encodes one direction: use encoding_scheme: two_point.")
            )
    if not data.domain.output.serves_kspace:
        # The image items are the phases of one frame that phase_contrast_flow maps to 3 components.
        key = "data.domain.output"
        if pc.encoding_scheme != "four_point_reference" or row.heart_phases != 1:
            out.append(
                (key, f"{key}: image serves the phases of a still four_point_reference scan; a cine or "
                 "one direction needs kspace.")
            )  # fmt: skip
        scanners = data.scanner_twin.scanners
        if uniform := [n for n, s in scanners.items() if s.target_receive == "uniform"]:
            why = "is of the images; the target of data.domain.output: image is a velocity, without one"
            out += [
                (key, f"{key}: uniform {why}.")
                for key in (f"data.scanner_twin.scanners.{n}.target_receive" for n in uniform)
            ]
    return out
