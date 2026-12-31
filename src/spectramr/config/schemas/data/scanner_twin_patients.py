"""Every protocol of ``data.scanner_twin`` is run, and every patient class has what its anatomy
needs."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS

__all__ = ["check_classes", "check_patients", "default_patients"]


def default_patients() -> list[str]:
    """The patient classes of a config that names none."""
    return [
        "brain/healthy",
        "brain/multiple_sclerosis",
        "brain/stroke/acute",
        "brain/stroke/subacute",
        "brain/stroke/chronic",
        "brain/tumour",
        "knee/healthy",
        "knee/cartilage_damage",
    ]


def check_classes(config: Any) -> None:
    """Refuse a class listed twice."""
    if len(set(config.patients)) != len(config.patients):
        raise ValueError(f"scanner_twin.patients repeats a class: {config.patients}")


def _check_one_anatomy(config: Any) -> None:
    """Refuse an item of several contrasts without several contrasts of one anatomy."""
    if not ITEM_KINDS[config.item].per_protocol and (
        len(config.protocol_of) != 1 or any(len(v) < 2 for v in config.protocol_of.values())
    ):
        raise ValueError(
            f"scanner_twin.item: {config.item} stacks the contrasts of one anatomy: protocol_of must "
            f"hold one anatomy with at least two protocols, got {config.protocol_of}"
        )


def check_patients(config: Any) -> None:
    """Refuse protocols no anatomy runs and patient classes without their entries."""
    _check_one_anatomy(config)
    used = {name for names in config.protocol_of.values() for name in names}
    if unknown := sorted(used - set(config.protocols)):
        raise ValueError(f"scanner_twin.protocol_of names unknown protocols {unknown}")
    if config.target_scan is not None:
        used |= set(config.target_scan.protocol_for.values())
    if unused := sorted(set(config.protocols) - used):
        raise ValueError(f"scanner_twin.protocols {unused} are in no protocol_of list")
    for patient in config.patients:
        parts = patient.split("+")[0].split("/")
        anatomy = parts[0]
        if len(parts) not in (2, 3) or anatomy not in ANATOMIES:
            raise ValueError(
                f"scanner_twin.patients: {patient!r} is not {'|'.join(ANATOMIES)}/pathology[/stage]"
            )
        missing = [
            key
            for key, table in (("protocol_of", config.protocol_of), ("fov_mm", config.fov_mm))
            if anatomy not in table
        ] + [f"scanners.{n}.snr0" for n, s in config.scanners.items() if anatomy not in s.snr0]
        if missing:
            raise ValueError(f"scanner_twin: anatomy {anatomy!r} has no entry in {missing}")
