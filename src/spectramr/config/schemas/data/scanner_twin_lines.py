"""``data.scanner_twin.phase_encode_axis``: the direction the simulated lines are encoded along."""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.data.scanner_twin_trajectories import is_noncartesian

__all__ = ["COLUMNS", "ROWS", "check_phase_encode_axis"]

#: Dims of the ``[coil, y, x]`` k-space that the lines are stepped along.
ROWS, COLUMNS = -2, -1


def check_phase_encode_axis(config: Any) -> None:
    """Refuse, with lines along columns, what has a direction the exchange of the axes does not
    carry over."""
    if config.phase_encode_axis != COLUMNS:
        return
    causes = {
        "physiology": config.physiology is not None,
        "blood_flow": config.blood_flow is not None,
        "diffusion_tensor": config.diffusion_tensor,
        "fibres": config.fibres is not None,
        **{f"protocols.{k}.file": p.file is not None for k, p in config.protocols.items()},
        **{
            f"protocols.{k}.family: {p.family}": is_noncartesian(p)
            for k, p in config.protocols.items()
        },
        **{
            f"scanners.{k}.errors.gradient_nonlinearity": s.errors is not None
            and s.errors.gradient_nonlinearity is not None
            for k, s in config.scanners.items()
        },
    }
    if found := sorted(name for name, held in causes.items() if held):
        raise ValueError(
            f"scanner_twin.phase_encode_axis: {COLUMNS} is not simulated with "
            f"{', '.join(f'scanner_twin.{name}' for name in found)}"
        )
