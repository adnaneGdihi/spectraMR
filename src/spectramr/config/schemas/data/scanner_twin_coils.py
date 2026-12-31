"""``data.scanner_twin.scanners.*``: coil counts that differ between the scanners of a run, and the
coils that exist at the fields of a scanner."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_dielectric import dielectric_fields
from spectramr.config.schemas.data.scanner_twin_draw import within

__all__ = [
    "check_coil_counts",
    "check_coil_field",
    "check_coil_kinds",
    "check_coil_redraw",
    "coil_count",
    "coil_counts_differ",
]


def coil_count(config: Any, preset: str) -> int:
    """The receive coils of ``preset``; ``config.n_coils`` when it names none."""
    return config.scanners[preset].n_coils or config.n_coils


def coil_counts_differ(config: Any) -> bool:
    return any(coil_count(config, name) != config.n_coils for name in config.scanners)


def check_coil_counts(config: Any) -> None:
    """``scanner_twin.n_coils`` is the width of every batch, so no scanner has more."""
    for name in config.scanners:
        if coil_count(config, name) > config.n_coils:
            raise ValueError(
                f"scanner_twin.scanners.{name}.n_coils {coil_count(config, name)} is above "
                f"scanner_twin.n_coils {config.n_coils}, the coil channels of every item"
            )


def _ask(kind: str, field_t: float, n_coils: int, limit: float, coils: Any) -> str | None:
    """Why ``kind`` is no coil at ``field_t``, or None. A file is asked for its field when it is read."""
    if kind in ("seeded", "solver"):
        return None
    any_field = kind == "dielectric" and coils.dielectric and coils.dielectric.body == "sphere"
    if not any_field and (kind == "dielectric") == (field_t <= limit):
        return (
            f"wire loops hold up to {limit} T, dielectric above it; a range that crosses it "
            "declares high_field_kind"
        )
    if kind == "dielectric":
        import torch

        try:
            dielectric_fields(coils, torch.zeros(3, 1, 1), n_coils, field_t, seed=0)
        except ValueError as exc:
            return str(exc)
    return None


def check_coil_kinds(config: Any) -> None:
    """Every field a scanner has or draws has a coil: its ``kind``, or ``high_field_kind`` where the
    library's wire loops end. The library is asked, at both ends of a drawn field."""
    for name, preset in config.scanners.items():
        kind, high = preset.coils.kind, preset.coils.high_field_kind
        if kind == "seeded" and high is None:
            continue
        from spectramr.core.native_extension import extension_submodule

        key = f"scanner_twin.scanners.{name}.coils"
        limit = extension_submodule(f"data.{key}.kind", "scanner_fields", ("MAX_FIELD_T",)).MAX_FIELD_T
        span = preset.draw.field_t if preset.draw else None
        fields = (span.low, span.high) if span else (preset.field_t or config.field_t,)
        if high is not None and (
            kind in ("seeded", "dielectric", "solver") or not span or span.high <= limit
        ):
            raise ValueError(
                f"{key}.high_field_kind is read by wire loops whose draw.field_t goes above {limit} T"
            )
        for field_t in fields:
            used = high if high is not None and field_t > limit else kind
            if why := _ask(used, field_t, coil_count(config, name), limit, preset.coils):
                raise ValueError(f"{key}: {used} is not a coil at {field_t:g} T: {why}")


def check_coil_field(preset: Any) -> None:
    """The direction and the range of the static field that the coils of ``preset`` hold for."""
    if preset.coils.kind == "solenoid" and preset.b0_axis == "z":
        raise ValueError(
            "scanner_twin.scanners.*.coils: a solenoid about z sees nothing of a magnetisation "
            "turning around B0 along z: set b0_axis to x or y"
        )
    along_z = {"dielectric", "solver"} & {preset.coils.kind, preset.coils.high_field_kind}
    if along_z and preset.b0_axis != "z":
        raise ValueError(f"scanner_twin.scanners.*.coils: {along_z.pop()} holds for b0_axis z")
    if preset.coils.kind == "solver" and preset.draw is not None and preset.draw.field_t is not None:
        raise ValueError("scanner_twin.scanners.*.draw.field_t: coils.solver is of one field")


def check_coil_redraw(coils: Any) -> None:
    """``redraw`` must change something, and ``vary`` is read only by redrawn wire loops."""
    key = "scanner_twin.scanners.*.coils"
    wire = coils.kind in ("loop_ring", "solenoid")
    ball = coils.dielectric is not None and coils.dielectric.body == "sphere"
    if coils.kind == "dielectric" and ball and coils.redraw != "run":
        raise ValueError(
            f"{key}.redraw {coils.redraw}: a seed changes nothing about the loops of body: sphere"
        )
    if coils.vary is not None and coils.redraw == "run":
        raise ValueError(f"{key}.vary is read with redraw: patient or item")
    if not wire or coils.redraw == "run":
        return
    if coils.vary is None:
        raise ValueError(
            f"{key}.redraw {coils.redraw}: a seed changes nothing about wire loops; declare vary"
        )
    reads = {"loop_ring": ("turn_deg", "shift_mm", "radius_mm", "loop_radius_mm"),
             "solenoid": ("shift_mm", "radius_mm", "length_mm")}[coils.kind]  # fmt: skip
    for name in type(coils.vary).model_fields:
        span = getattr(coils.vary, name)
        if span is None:
            continue
        if name not in reads:
            raise ValueError(f"{key}.vary.{name} changes nothing of a {coils.kind}")
        if name not in ("turn_deg", "shift_mm"):
            within(f"{key}.vary.{name}", getattr(coils, name), span)
