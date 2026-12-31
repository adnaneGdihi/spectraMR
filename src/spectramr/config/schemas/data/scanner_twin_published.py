"""``data.scanner_twin.published_values``: measured values in the place of the library's assumptions, each
from the study that ``spectramr_io.published_values`` names."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from spectramr.config.schemas.data.scanner_twin_draw_patient import class_row, drawn_fields
from spectramr.config.schemas.data.scanner_twin_labelled import GIVEN

__all__ = ["PublishedTable", "blood_is_read", "blood_tables", "check_published"]

_KEY = "scanner_twin.published_values"
PublishedTable = Literal["tissue", "cerebral_blood_flow", "perfusion", "permeability", "anisotropy", "brain_t1"]


def _reads_flow(config: Any) -> bool:
    """Whether a label takes its blood flow from a table: the block that plays it may state its own."""
    spin = config.spin_physics
    own = (
        spin is not None and spin.labelled_blood is not None and spin.labelled_blood.cbf is not None
    )
    return not own and _played(config, lambda p: p.asl is not None)


def _played(config: Any, used: Callable[[Any], bool]) -> bool:
    return any(used(config.protocols[n]) for names in config.protocol_of.values() for n in names)


#: Table to whether a run reads it, and what does.
_READ: dict[str, tuple[Callable[[Any], bool], str]] = {
    "cerebral_blood_flow": (
        _reads_flow,
        "a protocol with asl, unless spin_physics.labelled_blood.cbf states it",
    ),
    "perfusion": (
        lambda c: c.ivim is not None and c.ivim.fraction is None,
        "scanner_twin.ivim without a fraction",
    ),
    "permeability": (
        lambda c: _played(c, lambda p: p.contrast_minutes is not None),
        "a protocol with contrast_minutes",
    ),
    "anisotropy": (lambda c: c.diffusion_tensor, "scanner_twin.diffusion_tensor"),
}


def blood_tables(config: Any, anatomy: str | None = None) -> list[str]:
    """The tables a run reads of how a tissue takes up blood or contrast agent, or those that ``anatomy`` is
    scanned with."""
    if anatomy is not None:
        config = config.model_copy(update={"protocol_of": {anatomy: config.protocol_of[anatomy]}})
    return [n for n in ("cerebral_blood_flow", "perfusion", "permeability") if _READ[n][0](config)]


def blood_is_read(config: Any) -> bool:
    return bool(blood_tables(config))


def check_published(config: Any) -> None:
    """Refuse a table that nothing reads, and tissue values of another field or of a person read from files."""
    if (names := config.published_values) is None:
        return
    for name, (reads, reader) in _READ.items():
        if name in names and not reads(config):
            raise ValueError(f"{_KEY}: {name} is read by {reader}: the run has none")
    if "brain_t1" in names:
        options = config.patient_options
        if options is not None and options.tissue_scale:
            raise ValueError(f"{_KEY}: brain_t1 sets the T1 that patient_options.tissue_scale sets too")
        if not any(class_row(p)[0] == "brain" for p in config.patients):
            raise ValueError(f"{_KEY}: brain_t1 is read by a brain: patients has none")
    if not (held := [n for n in ("tissue", "brain_t1") if n in names]):
        return
    if (fields := drawn_fields(config)) != [3.0] * len(fields):
        raise ValueError(f"{_KEY}: {held} holds the values of 3 T, a scanner is at {fields}")
    if real := [p for p in config.patients if class_row(p)[1] in GIVEN]:
        raise ValueError(f"{_KEY}: {held} is that of simulated patients, not of {real}")
