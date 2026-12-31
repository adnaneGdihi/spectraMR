"""SPEC-LIFECYCLE-001 U2: the PAC-Bayes certificate as a two-source operation reproduces the golden."""

import json

import pytest
import torch
from torch import nn

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.pac_bayes_op import PACBayesOpConfig
from spectramr.infrastructure.checkpoint_ops import pac_bayes as op
from spectramr.infrastructure.checkpoint_ops import registry
from spectramr.infrastructure.checkpoint_ops.types import OperationContext
from tests.fixtures.calibration_cohort import cohort
from tests.fixtures.golden_compare import assert_same_to_fp32
from tests.unit.infrastructure.checkpoint_ops._calibration_support import (
    golden_text,
    normalised,
    settings_of,
    source_of,
)

pytestmark = pytest.mark.unit

KNOBS = {
    "delta": 0.05,
    "tv_tolerance_tau": 0.05,
    "loss_bound_M": 1.0,
    "posterior_sigma": 1e-2,
    "prior_sigma": 1e-2,
    "num_mc_samples": 3,
    "loss_out_of_range": "truncate",
    "seed": 0,
}


def _ctx(tmp_path, *, sources=2, **knobs):
    torch.manual_seed(0)
    posterior, prior = nn.Conv2d(1, 1, 3, padding=1), nn.Conv2d(1, 1, 3, padding=1)
    with torch.no_grad():
        posterior.weight.zero_()
        posterior.weight[0, 0, 1, 1] = 1.0  # identity map: low NMSE
        posterior.bias.zero_()
    fresh = nn.Conv2d(1, 1, 3, padding=1)
    states = [source_of(posterior), source_of(prior)][:sources]
    return OperationContext(
        sources=states,
        config=PACBayesOpConfig(**{**KNOBS, **knobs}),
        loaders={"calibration": cohort()},
        device="cpu",
        model=fresh,
        load_weights=lambda i, part: fresh.load_state_dict(states[i]["models"][part]),
        settings=settings_of(),
        source_paths=[tmp_path / "q.pt", tmp_path / "p.pt"][:sources],
    )


def test_registered_with_two_sources():
    entry = registry.get_checkpoint_op("pac_bayes")
    assert entry.stage is LifecycleStage.CALIBRATE and entry.cls.max_sources == 2


def _certificate(tmp_path, **knobs) -> dict:
    result = op.PACBayes().run(_ctx(tmp_path, **knobs))
    return json.loads(normalised(result.report.certificate, tmp_path))


def test_the_operation_reproduces_the_characterisation_golden(tmp_path):
    """Every float to float32 rounding (a convolution rounds by the CPU's instruction set)."""
    assert_same_to_fp32(_certificate(tmp_path), json.loads(golden_text("pac_bayes")))


def test_the_golden_comparison_sees_another_seed(tmp_path):
    """PLANTED: another Monte Carlo draw, all else equal, must not pass for the golden."""
    got = {**_certificate(tmp_path, seed=1), "mc_seed": 0}
    with pytest.raises(AssertionError, match="bound"):
        assert_same_to_fp32(got, json.loads(golden_text("pac_bayes")))


def test_posterior_and_prior_hashes_are_stamped_and_the_bound_is_in_ops(tmp_path):
    state = op.PACBayes().run(_ctx(tmp_path)).state
    entry = state["meta"]["manifest"]["certificates"]["pac_bayes"]
    provenance = entry.pop("provenance")
    assert provenance["weights_sha256"] != provenance["prior_weights_sha256"]
    bound = state["ops"]["pac_bayes"]["pac_bayes_certificate"]
    assert bound.dtype == torch.float64 and float(bound) == entry["bound"]


def test_one_source_is_refused_and_mc_delta_must_stay_below_delta(tmp_path):
    with pytest.raises(ValueError, match="two sources"):
        op.PACBayes().run(_ctx(tmp_path, sources=1))
    with pytest.raises(ValueError, match="mc_delta"):
        PACBayesOpConfig(seed=0, delta=0.05, mc_delta=0.05)
