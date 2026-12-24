"""Characterization of the twin facts the theta prior (D1/D10) builds on or replaced."""

from __future__ import annotations

import ast
import inspect
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.enums import TwinSeverityAxis as Axis
from spectramr.config.schemas.severity_axes import reject_severity_overlap
from spectramr.infrastructure.logging.provenance import digital_twin_provenance
from spectramr.infrastructure.physics.digital_twin import receiver_noise
from spectramr.infrastructure.physics.digital_twin.levels import TRAINING_CORRUPTION_FACTOR
from spectramr.infrastructure.physics.digital_twin.provider import KwargsTwinBuild, TwinProvider
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator


def test_twin_provenance_is_written_for_a_bare_twin_and_for_a_twin_provider() -> None:
    # Rewritten with D1a: a strategy's provider used to get no record at all.
    bare = SimpleNamespace(simulator=DigitalTwinSimulator(im_size=(16, 16)))
    provided = SimpleNamespace(simulator=TwinProvider(KwargsTwinBuild({}), size=(16, 16)))
    config = SimpleNamespace()
    record = digital_twin_provenance(config, provided)
    assert record == digital_twin_provenance(config, bare)
    assert record["im_size"] == [16, 16] and record["theta_prior"] is None


def test_training_runs_at_one_corruption_factor_and_forward_defaults_to_it() -> None:
    default = inspect.signature(DigitalTwinSimulator.forward).parameters["corruption_factor"]
    assert TRAINING_CORRUPTION_FACTOR == 1.0
    assert default.default == TRAINING_CORRUPTION_FACTOR


def test_a_severity_level_is_one_scalar_knob_per_call_and_is_restored() -> None:
    sim = DigitalTwinSimulator(im_size=(16, 16), enable_b0=True)
    before = sim.b0_strength
    with sim.at_severity({Axis.B0: 1.5}):
        assert isinstance(sim.b0_strength, float)
        assert sim.b0_strength == pytest.approx(before * 1.5)
    assert sim.b0_strength == before


def test_a_severity_axes_overlap_with_another_owner_raises_naming_both() -> None:
    with pytest.raises(ValueError, match="one owner per axis"):
        reject_severity_overlap({"motion": 1}, degradation_ranges={"motion": (0.0, 1.0)})
    reject_severity_overlap({"motion": 1}, degradation_ranges={"b0": (0.0, 1.0)})


def test_the_receiver_noise_snr_is_drawn_from_the_global_rng_without_a_generator() -> None:
    calls = [
        n
        for n in ast.walk(ast.parse(inspect.getsource(receiver_noise)))
        if isinstance(n, ast.Call)
        and ast.unparse(n.func) == "torch.rand"
        and [ast.unparse(a) for a in n.args] == ["1"]
    ]
    assert len(calls) == 1
    assert "generator" not in {k.arg for k in calls[0].keywords}




def test_the_provider_holds_theta_and_the_twin_has_no_method_of_its_own() -> None:
    # Rewritten with D1: the provider is the one production entry; a bare twin uses at_theta().
    assert not hasattr(DigitalTwinSimulator, "at_theta")
    assert hasattr(TwinProvider, "at_theta")
