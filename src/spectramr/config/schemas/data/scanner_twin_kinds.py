"""Which ``data.scanner_twin.item`` kinds read which option; the one owner of that table."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

from spectramr.config.schemas.data.scanner_twin_families import SLAB_FAMILIES
from spectramr.config.schemas.data.scanner_twin_fat import is_pulse
from spectramr.config.schemas.data.scanner_twin_generators import GROWN, listed_generators
from spectramr.config.schemas.data.scanner_twin_option_rows import ANY as _ANY
from spectramr.config.schemas.data.scanner_twin_option_rows import PLAYED as _PLAYED
from spectramr.config.schemas.data.scanner_twin_option_rows import OptionRow as _OptionRow
from spectramr.config.schemas.data.scanner_twin_option_rows import field as _field
from spectramr.config.schemas.data.scanner_twin_option_rows import option as _row
from spectramr.config.schemas.data.scanner_twin_option_rows import rows as _rows
from spectramr.config.schemas.data.scanner_twin_patient_field import moving_field
from spectramr.config.schemas.data.scanner_twin_patient_kinds import PATIENT_ROWS
from spectramr.config.schemas.data.scanner_twin_scan_options import SCAN_OPTIONS
from spectramr.config.schemas.data.scanner_twin_shape import shaped
from spectramr.config.schemas.data.scanner_twin_spin import leaves_plane
from spectramr.config.schemas.data.scanner_twin_trajectories import is_noncartesian

__all__ = [
    "ITEM_KINDS",
    "ITEM_OPTIONS",
    "VOLUME_FAMILIES",
    "check_item_options",
    "item_refusal",
]


class _KindRow(NamedTuple):
    #: A cell per protocol; otherwise one cell, whose protocol name is the kind's.
    per_protocol: bool
    #: The field of ``data.scanner_twin`` that only this kind reads, declared with it.
    block: str | None = None
    #: Its slices are cuts of one body, in which a lesion is grown.
    slab: bool = False
    #: The contrast of the lesion is measured in every protocol, before the first step.
    visibility: bool = True
    #: The target lacks what ``corrects`` names; else the target options of the scanner decide.
    drops_corrects: bool = False
    #: An item is one scan of the image that is scored, with its k-space, mask and coil maps.
    one_measurement: bool = False
    #: It writes a sequence of its own, with what its block states.
    own_sequence: bool = False


ITEM_KINDS: dict[str, _KindRow] = {
    "scan": _KindRow(True, one_measurement=True),
    "session": _KindRow(False),
    "course": _KindRow(False, "course"),
    "stack": _KindRow(False, "neighbor_slices", slab=True),
    "volume": _KindRow(True, "volume", slab=True, visibility=False),
    "phase_contrast": _KindRow(True, "phase_contrast", visibility=False, own_sequence=True),
    "series": _KindRow(True, "functional", slab=True, visibility=False, drops_corrects=True),
    "saturation": _KindRow(True, "saturation", visibility=False),
    "cine": _KindRow(True, "cine", visibility=False),
    "tracer": _KindRow(True, "tracer", visibility=False),
    "quantity": _KindRow(True, "quantity", visibility=False, own_sequence=True),
}
#: The protocol families ``item: volume`` images.
VOLUME_FAMILIES = ("gradient_echo", "fast_spin_echo", *SLAB_FAMILIES)


def _measured(stages: bool) -> Callable[[Any], list[str]]:
    def used(config: Any) -> list[str]:
        if not stages:
            return ["scanner_twin.measured"] if config.measured is not None else []
        rows = [p for p in config.patients if p.split("/")[1:2] == ["measured"]]
        return [f"scanner_twin.patients {p}" for p in rows if len(p.split("/")) == 3]

    return used


#: The values of ``r2_prime`` that name the rates of every tissue.
_NAMED = ("published", "assumed")
ITEM_OPTIONS: dict[str, _OptionRow] = {
    "physiology": _row("scan session volume cine", _field("physiology")),
    "heart_function": _row("scan session stack volume cine", _field("heart_function")),
    "susceptibility": _row(
        "scan session stack volume phase_contrast series saturation cine tracer quantity",
        _field("susceptibility"),
    ),
    "patient_field": _row("scan session stack volume series saturation cine tracer", moving_field),
    "susceptibility_dephasing": _row(
        "scan session stack phase_contrast series saturation tracer", _field("susceptibility_dephasing")
    ),
    "r2_prime": _row(
        _PLAYED, lambda c: ["scanner_twin.r2_prime"] if isinstance(c.r2_prime, dict) else []
    ),
    "r2_prime_named": _row(
        "scan session stack volume phase_contrast series saturation tracer",
        lambda c: [f"scanner_twin.r2_prime: {v}"] if (v := c.r2_prime) in _NAMED else [],
    ),
    "blood_flow": _row("scan session stack volume", _field("blood_flow")),
    "spin_physics": _row("scan session stack volume", _field("spin_physics")),
    "ivim": _row("scan session stack", _field("ivim")),
    "diffusion_tensor": _row("scan session stack", _field("diffusion_tensor")),
    "asl": _row(
        "scan session stack volume", _rows("protocols", "asl", lambda p: p.asl is not None)
    ),
    "contrast_minutes": _row(
        "scan session stack volume",
        _rows("protocols", "contrast_minutes", lambda p: p.contrast_minutes is not None),
    ),
    "play_sum_shared": _row(
        "series", lambda c: ["scanner_twin.play_sum: shared"] if c.play_sum == "shared" else []
    ),
    "target_protocol": _row("session", _field("target_protocol")),
    "target_scan": _row("scan", _field("target_scan")),
    "contrast_sets": _row("session", _field("contrast_sets")),
    "errors": _row(
        f"{_ANY} phase_contrast series saturation cine tracer",
        _rows("scanners", "errors", lambda s: s.errors is not None),
    ),
    "through_plane": _row("volume", leaves_plane),
    "digitiser": _row(
        f"{_ANY} phase_contrast saturation tracer",
        _rows("scanners", "digitiser", lambda s: s.digitiser is not None),
    ),
    "artefacts": _row(
        f"{_ANY} tracer", _rows("scanners", "artefacts", lambda s: bool(s.artefacts)),
    ),
    "concomitant": _row(
        f"{_ANY} phase_contrast series saturation cine tracer",
        _rows("scanners", "concomitant", lambda s: bool(s.concomitant)),
    ),
    # A series samples its whole matrix.
    "acceleration": _row(
        f"{_ANY} phase_contrast saturation cine tracer quantity",
        _rows("scanners", "acceleration", lambda s: s.acceleration > 1),
    ),
    "target_scanner": _row(
        "scan", _rows("scanners", "target_scanner", lambda s: s.target_scanner == "ideal")
    ),
    "target_receive": _row(
        "scan phase_contrast",
        _rows("scanners", "target_receive", lambda s: s.target_receive == "uniform"),
    ),
    "file": _row(_PLAYED, _rows("protocols", "file", lambda p: p.file is not None)),
    "matrix": _row(_PLAYED, _rows("protocols", "matrix", lambda p: p.matrix is not None)),
    "fat_suppression": _row(
        f"{_ANY} series saturation cine tracer",
        _rows("protocols", "fat_suppression", lambda p: bool(p.fat_suppression)),
    ),
    "fat_pulse": _row(f"{_ANY} series", _rows("protocols", "fat_suppression as a pulse", is_pulse)),
    "scanner_fat_suppression": _row(
        f"{_ANY} series saturation tracer",
        _rows("scanners", "fat_suppression", lambda s: s.fat_suppression is not None),
    ),
    "averages": _row(
        "scan session stack volume quantity",
        _rows("protocols", "averages", lambda p: p.averaged),
    ),
    "ideal_spoiling": _row(
        f"{_ANY} phase_contrast tracer quantity",
        _rows("protocols", "ideal_spoiling", lambda p: p.ideal_spoiling),
    ),
    # The adjoint NUFFT grids one slice; the velocity pair and the series read ky rows.
    "noncartesian": _row(_PLAYED, _rows("protocols", "family", is_noncartesian)),
    # The families a volume plays are not listed: every kind reads those.
    "family": _row(
        f"{_PLAYED} phase_contrast series saturation cine tracer quantity",
        _rows("protocols", "family", lambda p: p.family not in VOLUME_FAMILIES),
    ),
    # A series writes its own sequence.
    "sequence_shape": _row(
        f"{_ANY} phase_contrast saturation cine tracer quantity",
        _rows("protocols", "max_grad_mt_m, max_slew_t_m_s, pulse_ms or rf_spoil_deg", shaped),
    ),
    "nonselective": _row(
        "volume",
        _rows("protocols", "selective", lambda p: not p.selective and p.family != "radial"),
    ),
    "view_order": _row(
        "volume", _rows("protocols", "view_order", lambda p: p.view_order != "radial")
    ),
    "phase_encode_axis": _row(
        "scan session",
        lambda c: ["scanner_twin.phase_encode_axis: -1"] if c.phase_encode_axis == -1 else [],
    ),
    "hidden_lesions": _row(
        "session course stack volume",
        lambda c: ["scanner_twin.hidden_lesions: report"] if c.hidden_lesions == "report" else [],
    ),
    "line_pattern": _row(
        f"{_PLAYED} phase_contrast saturation tracer quantity",
        _rows("scanners", "line_pattern", lambda s: s.line_pattern != "random"),
    ),
    "head_offset_mm": _row(
        "scan session", _rows("scanners", "head_offset_mm", lambda s: s.head_offset_mm is not None)
    ),
    "map_phase": _row(
        _PLAYED,
        _rows("scanners", "coils.map_phase", lambda s: s.coils.map_phase != "exact"),
    ),
    "maps": _row(
        "scan session", _rows("scanners", "coils.maps", lambda s: s.coils.maps != "exact")
    ),
    "noise_covariance": _row(
        _ANY,
        _rows("scanners", "coils.noise_covariance", lambda s: s.coils.noise_covariance is not None),
    ),
    "acquired_lines": _row(
        "scan session", _rows("protocols", "acquired_lines", lambda p: p.acquired_lines is not None)
    ),
    "echo_shift": _row(
        "scan session", _rows("protocols", "echo_shift", lambda p: bool(p.echo_shift))
    ),
    "target_averages": _row(
        "scan session",
        _rows("protocols", "target_averages", lambda p: p.target_averages is not None),
    ),
    # No network here applies data consistency to the coils' ky-kz samples of a volume.
    "kspace_output": _row("scan phase_contrast saturation quantity", None),
    "measured": _row("scan session course stack volume", _measured(stages=False)),
    "measured_stage": _row("scan session course stack volume", _measured(stages=True)),
    "scan": _row("scan", _field("scan")),
    "scanner_draw": _row(
        "scan session stack saturation", _rows("scanners", "draw", lambda s: s.draw is not None)
    ),
    "protocol_draw": _row(
        "scan session stack saturation", _rows("protocols", "draw", lambda p: p.draw is not None)
    ),
    "coil_redraw": _row(
        "scan session stack volume cine",
        _rows("scanners", "coils.redraw", lambda s: s.coils.redraw != "run"),
    ),
    **{name: _row(*row) for name, row in PATIENT_ROWS.items()},
    "rodent": _row("scan session stack volume", _field("rodent")),
    "grown_generator": _row(
        "scan session course stack volume series saturation tracer quantity", listed_generators(GROWN)
    ),
    **SCAN_OPTIONS,
    # Trained on one time point: no time course.
    "learned_generator": _row(
        "scan session stack volume series saturation tracer quantity", listed_generators(("learned",))
    ),
}


def item_refusal(option: str, paths: list[str], item: str) -> str | None:
    """Why ``item`` does not read ``paths``, which turn ``option`` on; None when it does."""
    kinds = ITEM_OPTIONS[option].kinds
    if not paths or item in kinds:
        return None
    read_by = ", ".join(k for k in ITEM_KINDS if k in kinds)
    return f"{', '.join(paths)} is read by item: {read_by}, not by {item}"


def check_item_options(config: Any) -> None:
    """Raise for a block without its kind, and for an option the kind of ``config`` does not read."""
    for kind, row in ITEM_KINDS.items():
        if row.block and (config.item == kind) != (getattr(config, row.block) is not None):
            raise ValueError(
                f"scanner_twin.{row.block} is read by item: {kind}: declare both or neither"
            )
    for option, row in ITEM_OPTIONS.items():
        if row.used and (message := item_refusal(option, row.used(config), config.item)):
            raise ValueError(message)
