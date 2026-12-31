"""The layouts the data-consistency slot converts, and what it refuses."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.solver_layer import MuSpec, solver_layer
from spectramr.infrastructure.physics.solver_slot import slot_inputs, slot_step
from tests.unit.infrastructure.physics._solver_problems import B, C, H, W, problem, split


def _interleaved(t: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(t).movedim(-1, 2).flatten(1, 2)


def test_every_layout_gives_the_solution_of_the_layer() -> None:
    params, call = split(problem("cg_sense", "cpu"))
    layer = solver_layer("cg_sense", params=params, mu=MuSpec(0.1))
    want = layer(**call)
    image, kspace, maps, mask = (call[k] for k in ("image", "kspace", "maps", "mask"))
    for k, m, s in (
        (kspace, mask, maps),
        (_interleaved(kspace), mask[:, 0], _interleaved(maps)),
        (torch.view_as_real(kspace), mask.expand(B, C, H, W), torch.view_as_real(maps)),
    ):
        inputs = slot_inputs(k, m, s)
        assert torch.equal(slot_step(layer, image[:, None], inputs)[:, 0], want)
        real = slot_step(layer, _interleaved(image[:, None]), inputs)
        assert real.shape == (B, 2, H, W)
        assert torch.equal(torch.complex(real[:, 0], real[:, 1]), want)


def test_one_coil_needs_no_maps_and_more_do() -> None:
    _, call = split(problem("cg_sense", "cpu"))
    _, _, maps = slot_inputs(call["kspace"][:, :1], call["mask"], None)
    assert (maps == 1).all()
    with pytest.raises(ValueError, match="needs the coil maps"):
        slot_inputs(call["kspace"], call["mask"], None)


def test_a_missing_measurement_and_a_magnitude_image_are_refused() -> None:
    params, call = split(problem("cg_sense", "cpu"))
    with pytest.raises(ValueError, match="no k-space"):
        slot_inputs(None, call["mask"], None)
    with pytest.raises(ValueError, match="no mask"):
        slot_inputs(call["kspace"], None, None)
    inputs = slot_inputs(call["kspace"], call["mask"], call["maps"])
    with pytest.raises(ValueError, match="one complex image"):
        slot_step(solver_layer("cg_sense", params=params), torch.zeros(B, 1, H, W), inputs)


def test_the_layouts_are_converted_bitwise() -> None:
    from spectramr.infrastructure.physics.solver_slot import _complex

    t = torch.randn(B, C, H, W, dtype=torch.complex64)
    for given in (t, _interleaved(t), _interleaved(t).double(), torch.view_as_real(t)):
        assert torch.equal(_complex(given), t)
    assert _complex(t[:, 0]).shape == (B, 1, H, W)
    with pytest.raises(ValueError, match="no pairs"):
        _complex(torch.zeros(B, 3, H, W))
