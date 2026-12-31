"""What a config must satisfy before any scan: errors by known names."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_trajectories import steps_ky
from spectramr.data.plane.datasets._scanner_twin_coil_maps import require_solver
from spectramr.data.plane.datasets._scanner_twin_conditions import (
    _errors_library,
    _nonlinearity,
    _shared_errors,
)

__all__ = ["require_fields"]


def require_fields(config: Any) -> None:
    """Refuse, before any scan, errors by an unknown name or without a scale of an anatomy."""
    for name, preset in config.scanners.items():
        if preset.errors is not None:
            _shared_errors(preset.errors)
            _nonlinearity(preset.errors.gradient_nonlinearity)
            if preset.errors.draw is not None:
                anatomies = {patient.split("/")[0] for patient in config.patients}
                if missing := sorted(anatomies - set(preset.errors.draw.scales)):
                    raise ValueError(
                        f"scanner_twin.scanners.{name}.errors.draw.scales has no entry for {missing}"
                    )
        if preset.coils.solver is not None:
            require_solver(config, name)
        if preset.artefacts and any(not steps_ky(p) for p in config.protocols.values()):
            raise ValueError(
                f"scanner_twin.scanners.{name}.artefacts takes the sampled lines as ky rows, which "
                "a protocol of a file, radial or spiral need not have"
            )
    rows = (*config.protocols.values(), *config.scanners.values())
    if any(row.fat_suppression for row in rows):
        _errors_library("protocols.*.fat_suppression")
