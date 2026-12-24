"""SPEC-LIFECYCLE-001 D1: the theta-prior schema, its mount on the twin config and its hash."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.enums import TwinSeverityAxis
from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.config.schemas.theta_prior import (
    AxisPrior,
    RampSpec,
    ThetaDraw,
    ThetaPriorConfig,
    theta_prior_sha256,
)

_DT = DigitalTwinConfig


_UNI = {"family": "uniform", "low": 1.0, "high": 1.5}


def _prior(axes: dict, **kw: object) -> ThetaPriorConfig:
    return ThetaPriorConfig.model_validate({"axes": axes, **kw})


def test_an_axis_prior_is_frozen_closed_and_positive() -> None:
    p = AxisPrior.model_validate(_UNI)
    with pytest.raises(ValidationError):
        p.low = 2.0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        AxisPrior.model_validate({**_UNI, "bogus": 1})
    for bad in ({"low": 0.0}, {"high": -1.0}, {"family": "gaussian"}, {"low": float("nan")}):
        with pytest.raises(ValidationError):
            AxisPrior.model_validate({**_UNI, **bad})


def test_a_ramp_needs_a_positive_start_and_at_least_one_epoch() -> None:
    assert RampSpec(start_high=1.2, epochs=3).epochs == 3
    for bad in ({"start_high": 0.0, "epochs": 3}, {"start_high": 1.2, "epochs": 0}):
        with pytest.raises(ValidationError):
            RampSpec.model_validate(bad)


def test_prior_keys_are_the_twin_axes_plus_acceleration_only() -> None:
    cfg = _prior({"motion": _UNI, "acceleration": {"family": "fixed", "low": 4.0}})
    assert set(cfg.axes) == {TwinSeverityAxis.MOTION, "acceleration"}
    with pytest.raises(ValidationError):
        _prior({"not_an_axis": _UNI})


def test_min_regime_mass_is_an_open_unit_interval_and_the_config_is_frozen() -> None:
    assert _prior({"motion": _UNI}, min_regime_mass=0.05).min_regime_mass == 0.05
    for bad in (0.0, 1.0, float("nan")):
        with pytest.raises(ValidationError):
            _prior({"motion": _UNI}, min_regime_mass=bad)
    with pytest.raises(ValidationError):
        _prior({"motion": _UNI}).min_regime_mass = 0.1  # type: ignore[misc]


def test_a_theta_draw_is_a_frozen_dataclass() -> None:
    d = ThetaDraw(levels={TwinSeverityAxis.B0: 1.2}, acceleration=None, epoch=3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.epoch = 4  # type: ignore[misc]


def test_the_prior_is_mounted_on_the_twin_config_and_defaults_to_none() -> None:
    assert DigitalTwinConfig().theta_prior is None
    dt = DigitalTwinConfig.model_validate({"theta_prior": {"axes": {"noise": _UNI}}})
    assert dt.theta_prior == _prior({"noise": _UNI})


def test_an_unknown_family_or_an_unread_field_raises() -> None:
    for bad in (
        {"family": "gaussian", "low": 1.0, "high": 2.0},
        {"family": "fixed", "low": 1.0, "high": 2.0},
        {"family": "uniform", "low": 2.0, "high": 1.0},
        {"family": "choice", "values": [1.0, 2.0], "weights": [1.0]},
        {"family": "choice", "low": 1.0},
        {**_UNI, "regimes": {"r": (2.0, 1.0)}},
        {**_UNI, "ramp": {"start_high": 3.0, "epochs": 2}},
    ):
        with pytest.raises(ValidationError):
            AxisPrior.model_validate(bad)
    with pytest.raises(ValidationError):
        _prior({})


def test_analytic_mass_per_family_and_under_a_ramp() -> None:
    uni = AxisPrior.model_validate({"family": "uniform", "low": 1.0, "high": 3.0})
    assert uni.mass(1.0, 2.0, 0) == pytest.approx(0.5)
    log = AxisPrior.model_validate({"family": "log_uniform", "low": 1.0, "high": 4.0})
    assert log.mass(1.0, 2.0, 0) == pytest.approx(0.5)
    pick = AxisPrior.model_validate({"family": "choice", "values": [1.0, 2.0], "weights": [1, 3]})
    assert (pick.mass(1.0, 2.0, 0), pick.mass(1.5, 2.0, 0)) == pytest.approx((1.0, 0.75))
    ramp = {"start_high": 2.0, "epochs": 4}
    ramped = AxisPrior.model_validate({"family": "uniform", "low": 1.0, "high": 3.0, "ramp": ramp})
    assert [ramped.high_at(e) for e in (0, 2, 4, 9)] == pytest.approx([2.0, 2.5, 3.0, 3.0])
    assert (ramped.mass(2.0, 3.0, 0), ramped.mass(2.0, 3.0, 4)) == pytest.approx((0.0, 0.5))


def test_the_schema_module_is_reachable_from_a_cold_import() -> None:
    code = "import spectramr.config.schemas.theta_prior as m; print(hasattr(m, 'ThetaPriorConfig'))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["True"]


def test_no_prior_hashes_to_none_and_a_prior_to_a_sha256_hex() -> None:
    assert theta_prior_sha256(_DT()) is None
    digest = theta_prior_sha256(_DT(theta_prior=_prior({"noise": _UNI})))
    assert len(digest) == 64 and int(digest, 16) >= 0


def test_the_hash_is_stable_across_key_order() -> None:
    a = _prior({"noise": _UNI, "motion": _UNI})
    b = _prior({"motion": _UNI, "noise": _UNI})
    # motion is off on a default twin, and an unread axis raises: the plant now enables it.
    on = {"enable_motion": True}
    assert theta_prior_sha256(_DT(**on, theta_prior=a)) == theta_prior_sha256(
        _DT(**on, theta_prior=b)
    )


def test_the_hash_changes_when_a_twin_base_knob_changes() -> None:
    prior = _prior({"b0": _UNI})
    base = theta_prior_sha256(_DT(enable_b0=True, b0_strength=1.0, theta_prior=prior))
    assert base != theta_prior_sha256(_DT(enable_b0=True, b0_strength=0.5, theta_prior=prior))


def test_the_hash_raises_on_a_nan_in_the_twin_base() -> None:
    dt = _DT.model_construct(theta_prior=_prior({"noise": _UNI}), snr_min=float("nan"))
    with pytest.raises(ValueError, match=r"nan|NaN|finite"):
        theta_prior_sha256(dt)


# The two law plants stay red: the laws live in infrastructure, which config may not import
# (rule 5). ``require_valid_prior`` raises on both and the manifest calls it before the hash.
@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception, reason="SPEC-LIFECYCLE-001 D1")
def test_the_hash_raises_on_an_axis_the_configured_twin_does_not_read() -> None:
    dt = _DT(theta_prior=_prior({"gibbs": _UNI}))
    with pytest.raises(ValueError, match="gibbs"):
        theta_prior_sha256(dt)


@pytest.mark.xfail(strict=True, raises=pytest.fail.Exception, reason="SPEC-LIFECYCLE-001 D1")
def test_the_hash_raises_when_high_is_past_the_laws_bound() -> None:
    dt = _DT(enable_b0=True, b0_strength=1.0, theta_prior=_prior({"b0": {**_UNI, "high": 2.5}}))
    with pytest.raises(ValueError, match="b0"):
        theta_prior_sha256(dt)


def test_the_hash_raises_on_an_axis_also_owned_by_degradation_ranges() -> None:
    dt = _DT(
        enable_b0=True,
        degradation_ranges={"b0": (0.0, 1.0)},
        theta_prior=_prior({"b0": _UNI}),
    )
    with pytest.raises(ValueError, match="one owner per axis"):
        theta_prior_sha256(dt)


def test_the_hash_raises_when_analytic_mass_is_below_min_regime_mass() -> None:
    low = {"family": "uniform", "low": 1.0, "high": 2.0, "regimes": {"hard": (1.9, 2.0)}}
    dt = _DT(enable_motion=True, theta_prior=_prior({"motion": low}, min_regime_mass=0.2))
    with pytest.raises(ValueError, match="hard"):
        theta_prior_sha256(dt)


def test_the_hash_raises_when_a_ramp_starves_a_regime_at_epoch_zero() -> None:
    ramp = {"start_high": 1.2, "epochs": 5}
    ramped = {**_UNI, "high": 2.0, "regimes": {"hard": (1.5, 2.0)}, "ramp": ramp}
    dt = _DT(enable_motion=True, theta_prior=_prior({"motion": ramped}, min_regime_mass=0.05))
    with pytest.raises(ValueError, match="hard"):
        theta_prior_sha256(dt)
