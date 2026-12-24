"""``apply_registry_axis``: the one path from a master seed to a domain-matched registry axis."""

from __future__ import annotations

import torch

from spectramr.infrastructure.physics.degradations.apply_axis import (
    MASTER_SEED_BOUND,
    apply_registry_axis,
    fresh_master_seed,
)
from spectramr.infrastructure.physics.degradations.registry import (
    apply_degradation,
    derive_axis_seed,
)


def _x(complex_: bool = False) -> torch.Tensor:
    x = torch.rand(2, 1, 24, 24, generator=torch.Generator().manual_seed(1)) + 0.1
    return torch.polar(x, torch.full_like(x, 0.4)) if complex_ else x


def test_seed_is_derived_per_axis_from_the_master() -> None:
    x = _x(complex_=True)
    want = apply_degradation("rigid_motion", x, 0.5, seed=derive_axis_seed(7, "rigid_motion"))
    assert torch.equal(apply_registry_axis("rigid_motion", x, 0.5, 7), want)


def test_real_magnitude_input_stays_real() -> None:
    out = apply_registry_axis("rigid_motion", _x(), 0.5, 7)
    assert not out.is_complex() and out.dtype == torch.float32


def test_complex_input_keeps_its_phase_on_a_magnitude_only_axis() -> None:
    x = _x(complex_=True)
    out = apply_registry_axis("rician", x, 0.5, 3)
    assert out.is_complex()
    assert torch.allclose(torch.angle(out), torch.angle(x), atol=1e-5)


def test_fresh_master_seed_is_in_range() -> None:
    assert 0 <= fresh_master_seed() < MASTER_SEED_BOUND
