"""``severity_scaling``: the per-axis laws, the restore contract and the load-time bounds."""

from __future__ import annotations

import math

import pytest

from spectramr.config.schemas.enums import TwinSeverityAxis as Axis
from spectramr.config.schemas.physics import DigitalTwinConfig, MultiAcquisitionConfig
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.multi_acquisition import MultiAcquisitionSimulator
from spectramr.infrastructure.physics.severity_laws import SEVERITY_LAWS
from spectramr.infrastructure.physics.severity_scaling import (
    scalable_axes,
    scaled,
    severity_bound_violation,
    training_values,
)

IM_SIZE = (32, 32)


def _twin(**kw: object) -> DigitalTwinSimulator:
    base = {
        "motion_severity": 1.0,
        "b0_strength": 0.37,
        "b1_strength": 0.13,
        "snr_range": (6.9897, 21.9897),
        "gibbs_truncation": 0.85,
        "eddy_strength": 0.1,
        "gradient_nonlinearity_severity": 2e-6,
        "chemical_shift_hz": 1171.875,
        "spike_probability": 0.01,
        "rf_zipper_intensity": 0.15,
        "crosstalk_fraction": 0.05,
    }
    return DigitalTwinSimulator(im_size=IM_SIZE, **{**base, **kw})


# axis -> (attribute, nominal on _twin(), value at x2)
TWIN_AT_2 = {
    Axis.MOTION: ("_motion_severity", 1.0, 2.0),
    Axis.B0: ("b0_strength", 0.37, 0.74),
    Axis.B1: ("b1_strength", 0.13, 0.26),
    Axis.GIBBS: ("gibbs_truncation", 0.85, 0.7),
    Axis.EDDY_CURRENT: ("eddy_strength", 0.1, 0.2),
    Axis.GRADIENT_NONLINEARITY: ("gradient_nonlinearity_severity", 2e-6, 4e-6),
    Axis.CHEMICAL_SHIFT: ("chemical_shift_hz", 1171.875, 2343.75),
    Axis.SPIKE_NOISE: ("spike_probability", 0.01, 0.02),
    Axis.RF_ZIPPER: ("rf_zipper_intensity", 0.15, 0.3),
    Axis.RF_CROSSTALK: ("crosstalk_fraction", 0.05, 0.1),
}


@pytest.mark.parametrize("axis", list(TWIN_AT_2))
def test_each_twin_law_scales_inside_and_restores(axis: Axis) -> None:
    attr, nominal, at_two = TWIN_AT_2[axis]
    sim = _twin()
    with scaled(sim, {axis: 2.0}):
        assert getattr(sim, attr) == pytest.approx(at_two)
    assert getattr(sim, attr) == nominal


@pytest.mark.parametrize("axis", [*TWIN_AT_2, Axis.NOISE])
def test_each_twin_law_restores_when_the_block_raises(axis: Axis) -> None:
    sim = _twin()
    before = {law.attr: getattr(sim, law.attr) for law in SEVERITY_LAWS[(type(sim), axis)]}
    with pytest.raises(RuntimeError, match="boom"), scaled(sim, {axis: 1.5}):
        raise RuntimeError("boom")
    assert {attr: getattr(sim, attr) for attr in before} == before


def test_noise_x2_lowers_both_snr_ends_by_6_02_db() -> None:
    sim = _twin(snr_range=(10.0, 25.0))
    with scaled(sim, {Axis.NOISE: 2.0}):
        lo, hi = sim.snr_range
    drop = 20.0 * math.log10(2.0)
    assert drop == pytest.approx(6.0206, abs=1e-4)
    assert (lo, hi) == pytest.approx((10.0 - drop, 25.0 - drop))


def test_noise_below_the_1_db_floor_is_refused() -> None:
    sim = _twin()
    with pytest.raises(ValueError, match="below 1 dB"), scaled(sim, {Axis.NOISE: 3.0}):
        pass
    assert sim.snr_range == (6.9897, 21.9897)


def test_gibbs_past_the_retained_fraction_bound_raises_and_sets_nothing() -> None:
    sim = _twin()
    # discarded 0.15 x 5 = 0.75 -> retained 0.25 < 0.3
    with (
        pytest.raises(ValueError, match=r"below 0\.3"),
        scaled(sim, {Axis.MOTION: 2.0, Axis.GIBBS: 5.0}),
    ):
        pass
    assert (sim._motion_severity, sim.gibbs_truncation) == (1.0, 0.85)


def test_an_unknown_axis_raises() -> None:
    with (
        pytest.raises(ValueError, match="not a valid TwinSeverityAxis"),
        scaled(_twin(), {"warp": 2.0}),
    ):
        pass


def test_an_axis_without_a_law_for_the_simulator_class_raises() -> None:
    sim = _twin()
    with (
        pytest.raises(ValueError, match="no severity law for subvoxel_shift"),
        scaled(sim, {Axis.SUBVOXEL_SHIFT: 2.0}),
    ):
        pass


def test_a_non_positive_level_raises() -> None:
    with pytest.raises(ValueError, match="finite and > 0"), scaled(_twin(), {Axis.B0: 0.0}):
        pass


def test_the_float_form_reproduces_the_pre_axis_motion_b0_b1_values_exactly() -> None:
    # Characterised against the pre-change `*=` form: x3 of (1.0, 0.37, 0.13).
    sim = _twin()
    with sim.at_severity(3.0):
        assert (sim._motion_severity, sim.b0_strength, sim.b1_strength) == (
            3.0,
            1.1099999999999999,
            0.39,
        )
        assert sim.snr_range == (6.9897, 21.9897)
        assert sim.gibbs_truncation == 0.85
    assert (sim._motion_severity, sim.b0_strength, sim.b1_strength) == (1.0, 0.37, 0.13)


# ── MultiAcquisitionSimulator ──


@pytest.mark.parametrize(
    ("method", "axis", "attr", "nominal", "at_two"),
    [
        ("dual_echo", Axis.B0, "b0_range_hz", (-80.0, 80.0), (-160.0, 160.0)),
        ("bssfp_banding", Axis.B0, "b0_bssfp_range_hz", (-60.0, 60.0), (-90.0, 90.0)),
        ("afi", Axis.B1, "b1_range", (0.7, 1.3), (0.4, 1.6)),
        ("subvoxel_sr", Axis.SUBVOXEL_SHIFT, "subvoxel_max_shift_px", 1.0, 2.0),
    ],
)
def test_each_macq_law_scales_and_restores(
    method: str, axis: Axis, attr: str, nominal: object, at_two: object
) -> None:
    sim = MultiAcquisitionSimulator(method)
    level = 1.5 if method == "bssfp_banding" else 2.0
    with scaled(sim, {axis: level}):
        assert getattr(sim, attr) == pytest.approx(at_two)
    assert getattr(sim, attr) == nominal
    with pytest.raises(RuntimeError, match="boom"), scaled(sim, {axis: level}):
        raise RuntimeError("boom")
    assert getattr(sim, attr) == nominal


def test_macq_axis_the_method_does_not_read_raises() -> None:
    sim = MultiAcquisitionSimulator("dual_echo")
    with pytest.raises(ValueError, match="reads nothing for b1"), sim.at_severity({Axis.B1: 2.0}):
        pass


# ── load-time: scalable_axes and severity_bound_violation ──


def test_scalable_axes_follow_the_enable_flags_and_the_profile() -> None:
    dt = DigitalTwinConfig(enable_motion=True, enable_b0=True, enable_gibbs=True)
    axes = scalable_axes(DigitalTwinSimulator, dt)
    assert {Axis.MOTION, Axis.B0, Axis.NOISE, Axis.GIBBS} <= set(axes)
    assert Axis.B1 not in axes and Axis.CHEMICAL_SHIFT not in axes
    no_gibbs = DigitalTwinConfig(enable_gibbs=True, gibbs_truncation=1.0)
    assert Axis.GIBBS not in scalable_axes(DigitalTwinSimulator, no_gibbs)


def test_scalable_macq_axes_follow_the_method_and_the_real_stack() -> None:
    assert scalable_axes(
        MultiAcquisitionSimulator, MultiAcquisitionConfig(enabled=True, method="afi")
    ) == (Axis.B1,)
    real = MultiAcquisitionConfig(enabled=True, method="bssfp_banding", use_real_stack=True)
    assert scalable_axes(MultiAcquisitionSimulator, real) == ()


# One planted violation per bound shape (non-negotiable 15).
_TWIN_ALL_ON = {
    "enable_motion": True,
    "enable_b0": True,
    "enable_b1": True,
    "enable_gibbs": True,
    "enable_spike_noise": True,
}


@pytest.mark.parametrize(
    ("overrides", "axis", "s_max", "message"),
    [
        ({"b0_strength": 1.0}, Axis.B0, 3.0, "exceeds the bound 2"),
        ({"b1_strength": 0.8}, Axis.B1, 3.0, "exceeds the bound 2"),
        ({}, Axis.NOISE, 3.0, "below 1 dB"),
        ({"gibbs_truncation": 0.85}, Axis.GIBBS, 5.0, "below 0.3"),
        ({"spike_probability": 0.1}, Axis.SPIKE_NOISE, 11.0, "exceeds the bound 1"),
    ],
)
def test_twin_bound_violations_are_reported(
    overrides: dict[str, float], axis: Axis, s_max: float, message: str
) -> None:
    dt = DigitalTwinConfig(**{**_TWIN_ALL_ON, **overrides})
    found = severity_bound_violation(DigitalTwinSimulator, dt, [axis], s_max)
    assert found is not None and message in found


@pytest.mark.parametrize(
    ("method", "axis", "s_max", "message"),
    [
        ("double_angle", Axis.B1, 4.0, "non-positive flip scale"),
        ("bssfp_banding", Axis.B0, 2.0, "leaves the bSSFP period"),
    ],
)
def test_macq_bound_violations_are_reported(
    method: str, axis: Axis, s_max: float, message: str
) -> None:
    cfg = MultiAcquisitionConfig(enabled=True, method=method)
    found = severity_bound_violation(MultiAcquisitionSimulator, cfg, [axis], s_max)
    assert found is not None and message in found


def test_an_axis_the_config_does_not_read_is_reported() -> None:
    found = severity_bound_violation(DigitalTwinSimulator, DigitalTwinConfig(), [Axis.B1], 2.0)
    assert found is not None and "does not read b1" in found


def test_an_in_bounds_grid_passes() -> None:
    dt = DigitalTwinConfig(**_TWIN_ALL_ON)
    axes = [Axis.MOTION, Axis.B0, Axis.B1, Axis.NOISE, Axis.GIBBS, Axis.SPIKE_NOISE]
    assert severity_bound_violation(DigitalTwinSimulator, dt, axes, 1.5) is None


def test_training_values_record_what_the_simulator_holds() -> None:
    from spectramr.infrastructure.physics.multi_acquisition import MultiAcquisitionSimulator

    mrf = training_values(MultiAcquisitionSimulator("mrf", b1_range=(0.95, 1.05)))
    assert mrf == {"b1": {"b1_range": [0.95, 1.05]}}
    assert training_values(MultiAcquisitionSimulator("mrf")) == {}
    lowrank = training_values(MultiAcquisitionSimulator("lowrank_temporal"))
    assert lowrank == {"noise": {"temporal_noise_std": 0.1}}
