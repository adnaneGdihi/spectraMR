"""SPEC-LIFECYCLE-001 D1: the ``theta_prior_declared`` witness, one plant per shape.

The three plants still marked strict xfail name checks this witness does not make yet
(acceleration realisable at the patch size, worker persistence, held-out levels); their
config paths are inferred.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import pytest

from spectramr.infrastructure.validation.witness.checks import theta_prior_checks as proto

_UNI = {"family": "uniform", "low": 1.0, "high": 1.5}


def _config(prior: dict[str, Any], *, twin: dict[str, Any] | None = None, **blocks: Any) -> dict:
    twin = {"enabled": True, "theta_prior": prior, **(twin or {})}
    return {"physics": {"digital_twin": twin}, **blocks}


def _fails(config: dict[str, Any]) -> bool:
    return any(not v.passed for v in proto.check_theta_prior(config))


def test_the_witness_is_registered_through_the_package_walk_in_a_cold_process() -> None:
    code = (
        "import spectramr.infrastructure.validation.witness.checks;"
        "import spectramr.infrastructure.validation.witness.registry as w;"
        f"x = w.get_witness_registry().get('{proto.WITNESS_NAME}');"
        "print(x.name, x.stage, [str(t) for t in x.tiers])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split()[0] == proto.WITNESS_NAME


def test_a_valid_prior_is_clean_and_an_unknown_family_fails() -> None:
    assert proto.check_theta_prior(_config({"axes": {"noise": _UNI}})) == []
    assert _fails(_config({"axes": {"noise": {**_UNI, "family": "gaussian"}}}))


def test_a_config_without_a_prior_is_clean() -> None:
    assert proto.check_theta_prior({"physics": {"digital_twin": {"enabled": True}}}) == []


def test_an_axis_the_configured_twin_does_not_read_fails() -> None:
    assert _fails(_config({"axes": {"gibbs": _UNI}}))


def test_a_high_past_the_laws_bound_fails() -> None:
    twin = {"enable_b0": True, "b0_strength": 1.0}
    assert _fails(_config({"axes": {"b0": {**_UNI, "high": 2.5}}}, twin=twin))


def test_an_axis_also_in_degradation_ranges_fails() -> None:
    twin = {"enable_b0": True, "degradation_ranges": {"b0": [0.0, 1.0]}}
    assert _fails(_config({"axes": {"b0": _UNI}}, twin=twin))


def test_an_axis_also_in_progressive_degradations_fails() -> None:
    twin = {"enable_b0": True, "progressive_degradations": ["b0"]}
    assert _fails(_config({"axes": {"b0": _UNI}}, twin=twin))


def test_analytic_mass_below_min_regime_mass_fails_at_epoch_zero_of_a_ramp() -> None:
    ramped = {
        **_UNI,
        "high": 2.0,
        "regimes": {"hard": [1.5, 2.0]},
        "ramp": {"start_high": 1.2, "epochs": 5},
    }
    assert _fails(
        _config({"axes": {"motion": ramped}, "min_regime_mass": 0.05}, twin={"enable_motion": True})
    )


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="SPEC-LIFECYCLE-001 D1")
def test_an_acceleration_bound_not_realisable_at_the_patch_size_fails() -> None:
    twin = {"enable_undersampling": True, "mask_axis": "phase", "center_fraction": 0.08}
    prior = {"axes": {"acceleration": {"family": "uniform", "low": 4.0, "high": 20.0}}}
    assert _fails(_config(prior, twin=twin, data={"sampling": {"patch_size": [256, 256]}}))


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="SPEC-LIFECYCLE-001 D1")
def test_persistent_non_queue_workers_fail() -> None:
    loader = {"num_workers": 4, "persistent_workers": True}
    assert _fails(
        _config({"axes": {"noise": _UNI}}, data={"loader": loader, "queue": {"enabled": False}})
    )


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="SPEC-LIFECYCLE-001 D1")
def test_a_held_out_level_at_or_below_the_priors_high_fails() -> None:
    held = {"levels": [1.5, 2.0]}
    assert _fails(_config({"axes": {"noise": _UNI}}, validation={"twin": held}))
