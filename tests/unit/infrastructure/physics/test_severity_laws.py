"""``severity_laws``: the multi-acquisition B1 and temporal-noise laws and the inert axes."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.enums import TwinSeverityAxis as Axis
from spectramr.config.schemas.physics import MultiAcquisitionConfig
from spectramr.infrastructure.physics.multi_acquisition import MultiAcquisitionSimulator
from spectramr.infrastructure.physics.severity_laws import INERT_AXES, SEVERITY_LAWS
from spectramr.infrastructure.physics.severity_scaling import (
    scalable_axes,
    scaled,
    severity_bound_violation,
)

MACQ = MultiAcquisitionSimulator


def _cfg(method: str, **kw: object) -> MultiAcquisitionConfig:
    return MultiAcquisitionConfig(enabled=True, method=method, **kw)


def test_mrf_reads_b1_only_when_the_arm_declares_a_range() -> None:
    assert Axis.B1 not in scalable_axes(MACQ, _cfg("mrf"))
    assert Axis.B1 in scalable_axes(MACQ, _cfg("mrf", b1_range=(0.95, 1.05)))


def test_mrf_without_a_b1_range_refuses_a_b1_level() -> None:
    with (
        pytest.raises(ValueError, match="reads nothing for b1"),
        scaled(MACQ("mrf"), {Axis.B1: 2.0}),
    ):
        pass


def test_mrf_b0_inertness_holds_for_the_spoiled_gre_magnitude() -> None:
    """The INERT_AXES reason: a B0 map changes only the phase of the MRF transient."""
    import math

    import torch

    sim = MACQ("mrf")
    shape = (1, 1, 8, 8)
    t1, t2, pd = torch.full(shape, 800.0), torch.full(shape, 80.0), torch.ones(shape)
    b0 = torch.linspace(-80.0, 80.0, 64).view(shape)
    plain = sim._bloch(t1, t2, pd, 10.0, 2.0, math.radians(30.0))
    with_b0 = sim._bloch(t1, t2, pd, 10.0, 2.0, math.radians(30.0), b0_map=b0)
    assert torch.allclose(with_b0.abs(), plain.abs(), rtol=0.0, atol=1.5e-8)


def test_mrf_b1_level_scales_the_deviation_from_one() -> None:
    sim = MACQ("mrf", b1_range=(0.95, 1.05))
    with scaled(sim, {Axis.B1: 3.0}):
        assert sim.b1_range == pytest.approx((0.85, 1.15))
    assert sim.b1_range == (0.95, 1.05)


def test_a_b1_level_reaching_a_non_positive_flip_is_refused() -> None:
    why = severity_bound_violation(MACQ, _cfg("afi"), [Axis.B1], 4.0)
    assert why is not None and "non-positive" in why


def test_lowrank_noise_law_multiplies_the_std_and_restores_it() -> None:
    sim = MACQ("lowrank_temporal", temporal_noise_std=0.1)
    with scaled(sim, {Axis.NOISE: 1.5}):
        assert sim.temporal_noise_std == pytest.approx(0.15)
    assert sim.temporal_noise_std == 0.1
    assert Axis.NOISE in scalable_axes(MACQ, _cfg("lowrank_temporal"))


@pytest.mark.parametrize(("level", "refused"), [(8.0, False), (9.0, True)])
def test_lowrank_noise_is_refused_below_the_snr_floor(level: float, refused: bool) -> None:
    # 0.1 x 8 = 0.8 -> 1.94 dB; 0.1 x 9 = 0.9 -> 0.92 dB, under the 1 dB floor.
    why = severity_bound_violation(MACQ, _cfg("lowrank_temporal"), [Axis.NOISE], level)
    assert (why is not None) is refused


def test_mrf_b0_is_inert_and_says_why() -> None:
    assert (MACQ, "mrf", Axis.B0) in INERT_AXES
    why = severity_bound_violation(MACQ, _cfg("mrf"), [Axis.B0], 1.5)
    assert why is not None and "common phase" in why


def test_the_measured_stack_reads_neither_new_axis() -> None:
    cfg = MultiAcquisitionConfig(
        enabled=True, method="mrf", b1_range=(0.9, 1.1), use_real_stack=True
    )
    assert scalable_axes(MACQ, cfg) == ()


def test_every_law_attribute_exists_on_its_simulator() -> None:
    sims = {"mrf": MACQ("mrf", b1_range=(0.9, 1.1)), "lowrank_temporal": MACQ("lowrank_temporal")}
    for (cls, _axis), laws in SEVERITY_LAWS.items():
        if cls is not MACQ:
            continue
        for law in laws:
            for method in law.methods or ():
                if method in sims:
                    assert hasattr(sims[method], law.attr)
