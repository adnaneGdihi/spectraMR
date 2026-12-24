"""Every axis that takes a tensor input runs on a CUDA batch, wherever the input sits."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.degradations import apply_degradation
from spectramr.infrastructure.physics.degradations.geometry import (
    AcquisitionGeometry,
    AcquisitionMode,
)
from spectramr.infrastructure.physics.degradations.native_call import declared_native_axes

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")

B, C, H, W, D = 2, 4, 16, 24, 6


def _rand(*shape: int, seed: int = 1) -> torch.Tensor:
    return torch.rand(*shape, generator=torch.Generator().manual_seed(seed))


def _batch(*shape: int) -> torch.Tensor:
    return torch.complex(_rand(*shape, seed=2), _rand(*shape, seed=3)) + 2


_MAP = _rand(B, 1, H, W)
_COV = torch.eye(C) + 0.1 * torch.ones(C, C)
_MAPS = torch.polar(0.5 + _rand(1, C, H, W), 6.28 * _rand(1, C, H, W, seed=4))
_QMAPS = {"t1": 800 + 400 * _MAP, "t2": 60 + 40 * _MAP, "pd": 0.5 + _MAP}

SLICE_CASES = [
    ("chemical_shift", {"fat_fraction_map": _MAP}),
    ("magic_angle", {"foreground_mask": (_MAP > 0.3).float()}),
    ("chemical_shift_phase", {"fat_map": _MAP}),
    ("flow_ghosts", {"vessel_map": _MAP}),
    ("flow_voids", {"vessel_map": _MAP}),
    ("field_contrast", {"qmaps": _QMAPS}),
    ("correlated_coil_noise", {"coil_covariance": _COV}),
    ("correlated_coil_noise", {"coil_covariance": _COV.tolist()}),
    ("gfactor_noise", {"coil_covariance": (torch.eye(8) + 0.1).tolist()}),
    ("gfactor_noise", {"coil_maps": _MAPS, "coil_covariance": _COV}),
    ("pi_residual_aliasing", {"coil_covariance": _COV.tolist()}),
    ("pi_residual_aliasing", {"coil_maps": _MAPS}),
]


def _to(value, device: str):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _to(v, device) for k, v in value.items()}
    return value


def _check(axis: str, x: torch.Tensor, kwargs: dict, native: bool, **extra) -> None:
    outs = []
    for where in ("cuda", "cpu"):  # inputs may sit on either side of a CUDA batch
        given = {k: _to(v, where) for k, v in kwargs.items()}
        outs.append(apply_degradation(axis, x.cuda(), 0.6, seed=7, **given, **extra))
    assert outs[0].device.type == "cuda" and torch.equal(outs[0], outs[1])
    if native:  # torch kernels draw from a per-device generator, so only io matches the host
        host = apply_degradation(axis, x, 0.6, seed=7, **kwargs, **extra)
        assert float((outs[0].cpu() - host).abs().max()) <= 1e-3 * float(host.abs().max())


@pytest.mark.parametrize(("axis", "kwargs"), SLICE_CASES)
def test_a_slice_axis_takes_tensor_inputs(axis, kwargs):
    _check(axis, _batch(B, C, H, W), kwargs, axis in declared_native_axes())


@pytest.mark.parametrize(
    ("axis", "name"),
    [("off_resonance_slice_shift", "b0_map_hz"), ("inflow_enhancement", "vessel_map")],
)
def test_a_volume_axis_takes_tensor_inputs(axis, name):
    geometry = AcquisitionGeometry(
        mode=AcquisitionMode.MULTISLICE_2D, voxel_mm=(4.0, 1.0, 1.0), slice_thickness_mm=3.0
    )
    scale = 200.0 if name == "b0_map_hz" else 1.0
    inputs = {name: scale * _rand(B, 1, D, H, W)}
    _check(axis, _batch(B, 1, D, H, W), inputs, True, geometry=geometry)
