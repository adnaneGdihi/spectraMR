"""What moves in the layers of a slab, and the planes in which its volume flow is served. All data is
SIMULATED."""

from __future__ import annotations

from typing import Any

import torch

from spectramr.data.plane.datasets import _scanner_twin_blood as blood
from spectramr.data.plane.datasets import _scanner_twin_csf as csf
from spectramr.data.plane.datasets import _scanner_twin_flow_field as field
from spectramr.data.plane.datasets import _scanner_twin_vessel_physics as physics
from spectramr.data.plane.datasets._scanner_twin_targets import pooled
from spectramr.infrastructure.physics.fft_ops import ifftnc

__all__ = ["by_readout", "moving_layers", "served_planes", "stream_of"]


def stream_of(row: Any, flow: Any) -> Any:
    """``flow`` as a ``VolumeFlow``: that of a file is one in each heart phase."""
    return flow if row.flow_field is None else field.stream(flow, row)


def moving_layers(
    row: Any, anatomy: str, layers: list[Any], patient_seed: int
) -> tuple[list[Any], Any, str]:
    """``layers`` with what moves in them, the library's flow of a patient, and the vessel whose volume flow is
    served."""
    if row.flow_field is not None:
        return *field.placed(row, layers), field.VESSEL
    if row.csf is not None:
        return layers, csf.csf_flow(row, layers, patient_seed), csf.csf_part(row)
    drawn = blood.blood_of(row, anatomy, patient_seed)
    flow = blood.slab_flow(
        layers, drawn, profile=row.profile, inflow=row.inflow, frames=row.heart_phases
    )
    return layers, flow, blood.slab_vessel(drawn, anatomy)


def served_planes(
    flow: Any, vessel: str, layers: list[Any], scan: Any, fold: int
) -> list[tuple[int, torch.Tensor]]:
    """Two partitions, a quarter and three quarters along those that ``vessel`` runs through, and its share
    ``[y, x]`` in their pixels; between walls that move, ``[T, y, x]``."""
    lumen = physics.lumen_of(flow, vessel)
    through = lumen.flatten(1).any(1).nonzero().flatten()
    ends = [int(through[len(through) * k // 4]) // fold for k in (1, 3)]
    if flow.wall is not None:
        return list(zip(ends, physics.lumen_planes(scan, flow, vessel, ends), strict=True))
    thin = lambda z: range(z * fold, (z + 1) * fold)  # noqa: E731
    shares = [sum(pooled(layers[i], lumen[i])[0] for i in thin(z)) / fold for z in ends]
    return list(zip(ends, shares, strict=True))


def by_readout(kspace: torch.Tensor) -> torch.Tensor:
    """``[..., kz, ky, kx]`` as ``[..., x, ky, kz]``."""
    return ifftnc(kspace, dims=(-1,)).transpose(-1, -3)
