"""The auto-calibration box E2E-VarNet's sensitivity estimator reads from the rung mask.

Defined for 1-D Cartesian line masks only. The line axis is read off the mask itself, per
sample: a line mask is constant along its readout axis. Along the phase-encode axis the box
is the whole contiguous acquired run that contains the DC index ``N // 2``, asymmetric runs
included; along the readout axis it is everything. A fully sampled plane is its own box.
This keeps the cohort's guaranteed core in full, where fastMRI's ``2 * min(left, right)``
rule about ``N / 2`` drops part of it -- a declared deviation from the reference.
"""

from __future__ import annotations

import torch

__all__ = ["acs_box_defined", "centre_acs_box", "require_acs_box"]


def _line_axes(plane: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[B]`` flags: the plane is constant along H (lines are columns) / along W (lines are rows)."""
    acquired = plane[:, 0] > 0
    columns = (acquired == acquired[:, :1, :]).flatten(1).all(dim=1)
    rows = (acquired == acquired[:, :, :1]).flatten(1).all(dim=1)
    return columns, rows


def _dc_run(line: torch.Tensor) -> torch.Tensor:
    """``[B, N]`` acquired flags -> the whole contiguous acquired run through ``N // 2``."""
    n = line.shape[1]
    centre = n // 2
    acquired = (line > 0).long()
    right = torch.cumprod(acquired[:, centre:], dim=1).sum(dim=1)
    # An unacquired DC line has no run; the left count would otherwise start a bogus one.
    left = torch.cumprod(acquired[:, :centre].flip(1), dim=1).sum(dim=1) * (right > 0)
    index = torch.arange(n, device=line.device)
    return (index >= (centre - left)[:, None]) & (index < (centre + right)[:, None])


def centre_acs_box(plane: torch.Tensor) -> torch.Tensor:
    """``[B, 1, H, W]`` support -> the ACS box; all-zero for a sample where it is undefined."""
    columns, rows = _line_axes(plane)
    acquired = plane[:, 0] > 0
    along_w = _dc_run(acquired[:, 0, :])[:, None, :].expand_as(acquired)
    along_h = _dc_run(acquired[:, :, 0])[:, :, None].expand_as(acquired)
    box = torch.where(columns[:, None, None], along_w, along_h & rows[:, None, None])
    return box[:, None].to(plane.dtype)


def acs_box_defined(plane: torch.Tensor) -> torch.Tensor:
    """``[B]``: the sample is fully sampled or a 1-D line mask whose DC line is acquired."""
    columns, rows = _line_axes(plane)
    _, _, h, w = plane.shape
    return (columns | rows) & (plane[:, 0, h // 2, w // 2] > 0)


def require_acs_box(plane: torch.Tensor) -> None:
    """Raise when any sample has no ACS box; one host read, so keep it off the per-step path."""
    defined = acs_box_defined(plane)
    if not bool(defined.all()):
        bad = (~defined).nonzero().flatten().tolist()
        raise ValueError(
            "e2e_varnet_sens_maps: estimated reads the coil maps from the ACS box, which is "
            "defined only for a fully sampled plane or a 1-D Cartesian line mask whose DC line "
            f"is acquired; batch samples {bad} are neither. Use e2e_varnet_sens_maps: provided."
        )
