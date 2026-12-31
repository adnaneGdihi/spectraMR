"""The anatomies ``data.scanner_twin`` admits, one row each. To add one that ``spectramr_io`` can
render, add its row here; no other file of the config lists them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, NamedTuple

__all__ = ["ANATOMIES", "Anatomy", "late_entries"]


class _Row(NamedTuple):
    #: Default field of view, mm; it holds the whole body section.
    fov_mm: float
    #: ``snr0`` of the default preset (an assumption).
    snr0: float
    #: The default protocols; empty for an anatomy whose config must name its own.
    protocols: tuple[str, ...]
    #: Distance of the library's slices, mm.
    slice_mm: float
    #: Whether breathing and the heartbeat move it.
    moves: tuple[bool, bool] = (False, False)
    #: Whether a lesion shows is measured against the same patient without it, not against the ring
    #: around it: blood borders an infarct, a fatty liver fills its organ, and fluid or fat borders a disc.
    against_healthy: bool = False
    #: Whether it draws blood vessels or chambers.
    blood: bool = False
    #: Added after digests existed: its defaults are in no digest (``late_entries``).
    late: bool = False


ANATOMIES: dict[str, _Row] = {
    "brain": _Row(224.0, 12.0, ("t1w", "dwi_b0", "dwi_b1000"), 5.0),
    "knee": _Row(84.0, 60.0, ("t1w", "t2w_knee"), 3.0),
    "heart": _Row(380.0, 6.0, (), 8.0, (True, True), True, True),
    "abdomen": _Row(400.0, 6.0, (), 5.0, (True, False), True, True),
    "prostate": _Row(400.0, 6.0, (), 3.0, (True, False), True),
    "breast": _Row(360.0, 6.0, (), 4.0, against_healthy=True, blood=True, late=True),
    "lumbar_spine": _Row(300.0, 6.0, (), 4.0, against_healthy=True, late=True),
    "neck": _Row(200.0, 12.0, (), 4.0, against_healthy=True, blood=True, late=True),
    "shoulder": _Row(200.0, 12.0, (), 3.0, against_healthy=True, late=True),
    "fetus": _Row(400.0, 6.0, (), 4.0, (True, False), True, True, late=True),
    # Held still under anaesthesia; the coil of a small bore gives ``rodent.GAIN`` the signal of a brain's.
    "mouse_brain": _Row(20.0, 240.0, (), 0.8, late=True),
    "mouse_trunk": _Row(32.0, 240.0, (), 0.8, late=True),
    "rat_brain": _Row(32.0, 120.0, (), 0.8, late=True),
    "rat_trunk": _Row(50.0, 120.0, (), 0.8, late=True),
    "thorax": _Row(420.0, 6.0, (), 8.0, (True, True), True, True, late=True),
    "female_pelvis": _Row(400.0, 6.0, (), 4.0, (True, False), True, True, late=True),
    # Coronal, so its femoral vessels lie in the slice and are drawn at rest.
    "hip": _Row(400.0, 6.0, (), 3.0, against_healthy=True, late=True),
    # Head to pelvis in any plane, so its blood does not flow through the slice: it is drawn at rest.
    "connected_body": _Row(480.0, 6.0, (), 5.0, (True, True), True, late=True),
}


def late_entries(column: str) -> dict[str, dict[str, float]]:
    """``json_schema_extra`` of a table with a default per anatomy, ``column`` of its row."""
    return {"late_entries": {k: getattr(row, column) for k, row in ANATOMIES.items() if row.late}}


if TYPE_CHECKING:
    Anatomy = str
else:
    Anatomy = Literal[tuple(ANATOMIES)]
