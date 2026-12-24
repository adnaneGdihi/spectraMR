"""SPEC-LIFECYCLE-001 D1: the theta-prior sampler, ``at_theta`` and the prior validity owner."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.enums import TwinSeverityAxis
from spectramr.config.schemas.physics import DigitalTwinConfig
from spectramr.config.schemas.theta_prior import ThetaDraw, ThetaPriorConfig
from spectramr.infrastructure.physics.digital_twin.provider import KwargsTwinBuild, TwinProvider
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from spectramr.infrastructure.physics.digital_twin.theta_prior import (
    ThetaPriorSampler,
    at_theta,
    require_valid_prior,
    theta_prior_defects,
)

_PRIOR = ThetaPriorConfig.model_validate(
    {
        "axes": {
            "motion": {
                "family": "uniform",
                "low": 1.0,
                "high": 3.0,
                "regimes": {"mild": (1.0, 2.0), "strong": (2.0, 3.0)},
            },
            "b0": {"family": "log_uniform", "low": 0.5, "high": 2.0},
        }
    }
)


class _BoomError(Exception):
    """A plant's own failure, so the stub's NotImplementedError is never absorbed by the check."""


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def test_the_sampler_keeps_the_prior_and_holds_no_other_state() -> None:
    s = ThetaPriorSampler(_PRIOR)
    assert s.prior is _PRIOR
    assert vars(s) == {"prior": _PRIOR}


def test_a_draw_consumes_only_its_own_generator() -> None:
    torch.manual_seed(123)
    before = torch.get_rng_state()
    ThetaPriorSampler(_PRIOR).draw(_gen(0), epoch=0)
    assert torch.equal(torch.get_rng_state(), before)


def test_every_family_draws_inside_its_support_and_a_ramp_caps_early_epochs() -> None:
    prior = ThetaPriorConfig.model_validate(
        {
            "axes": {
                "motion": {"family": "choice", "values": [1.0, 2.0], "weights": [1.0, 3.0]},
                "noise": {"family": "fixed", "low": 1.25},
                "b0": {
                    "family": "uniform",
                    "low": 1.0,
                    "high": 2.0,
                    "ramp": {"start_high": 1.1, "epochs": 4},
                },
                "acceleration": {"family": "log_uniform", "low": 2.0, "high": 8.0},
            }
        }
    )
    s, g = ThetaPriorSampler(prior), _gen(3)
    assert s.axis_names == ("acceleration", "b0", "motion", "noise")
    early = [s.draw(g, epoch=0) for _ in range(300)]
    assert all(d.levels[TwinSeverityAxis.NOISE] == 1.25 for d in early)
    assert max(d.levels[TwinSeverityAxis.B0] for d in early) < 1.1
    assert all(2.0 <= d.acceleration < 8.0 for d in early)
    twos = sum(d.levels[TwinSeverityAxis.MOTION] == 2.0 for d in early)
    assert abs(twos - 225) <= 4 * math.sqrt(300 * 0.75 * 0.25)
    assert max(s.draw(g, epoch=4).levels[TwinSeverityAxis.B0] for _ in range(300)) > 1.5
    assert s.as_row(early[0])[0].item() == pytest.approx(early[0].acceleration)


def test_a_unit_draw_leaves_the_twin_output_bit_identical() -> None:
    """Multipliers of 1 are the identity, so the hold itself changes no sampled value."""
    sim = DigitalTwinSimulator(im_size=(16, 16), enable_b0=True)
    x = torch.randn(2, 1, 16, 16, generator=_gen(1))
    unit = ThetaDraw(
        levels={TwinSeverityAxis.B0: 1.0, TwinSeverityAxis.NOISE: 1.0}, acceleration=None, epoch=0
    )
    plain = sim(x, seed=11)
    with at_theta(sim, unit):
        held = sim(x, seed=11)
    assert all(torch.equal(a, b) for a, b in zip(plain, held, strict=True))
    scaled_draw = ThetaDraw(levels={TwinSeverityAxis.B0: 1.5}, acceleration=None, epoch=0)
    with at_theta(sim, scaled_draw):
        moved = sim(x, seed=11)
    assert not torch.equal(moved[0], plain[0])


def test_the_provider_holds_every_twin_at_a_draw() -> None:
    provider = TwinProvider(KwargsTwinBuild({"enable_b0": True}), size=(16, 16))
    before = provider.for_size((16, 16)).b0_strength
    draw = ThetaDraw(levels={TwinSeverityAxis.B0: 1.5}, acceleration=None, epoch=0)
    with provider.at_theta(draw):
        assert provider.for_size((16, 16)).b0_strength == pytest.approx(before * 1.5)
        assert provider.for_size((8, 8)).b0_strength == pytest.approx(before * 1.5)
    assert provider.for_size((8, 8)).b0_strength == before


def test_a_draw_with_a_rate_holds_the_acceleration_and_restores_it() -> None:
    sim = DigitalTwinSimulator(
        im_size=(32, 32), enable_undersampling=True, acceleration=4.0, mask_axis="y"
    )
    draw = ThetaDraw(levels={}, acceleration=6.0, epoch=0)
    with at_theta(sim, draw):
        assert sim.acceleration == 6.0
    assert sim.acceleration == 4.0


def test_the_validity_owner_names_each_defect_and_accepts_a_clean_prior() -> None:
    def twin(prior: dict, **kw: object) -> DigitalTwinConfig:
        return DigitalTwinConfig.model_validate({"theta_prior": {"axes": prior}, **kw})

    uni = {"family": "uniform", "low": 1.0, "high": 1.5}
    assert theta_prior_defects(DigitalTwinConfig()) == []
    assert theta_prior_defects(twin({"noise": uni})) == []
    require_valid_prior(twin({"b0": uni}, enable_b0=True))
    cases = {
        "does not read gibbs": twin({"gibbs": uni}),
        "exceeds the bound": twin({"b0": {**uni, "high": 2.5}}, enable_b0=True, b0_strength=1.0),
        "one owner per axis": twin({"b0": uni}, enable_b0=True, progressive_degradations=["b0"]),
        "apply_as_transform": twin({"noise": uni}, apply_as_transform=True),
        "enable_undersampling": twin({"acceleration": {"family": "fixed", "low": 4.0}}),
    }
    for needle, dt in cases.items():
        with pytest.raises(ValueError, match=needle):
            require_valid_prior(dt)


def test_theta_is_a_pure_function_of_the_generator_seed_and_epoch() -> None:
    s = ThetaPriorSampler(_PRIOR)
    a, b = s.draw(_gen(7), epoch=2), s.draw(_gen(7), epoch=2)
    assert a == b
    assert s.draw(_gen(8), epoch=2) != a
    assert torch.equal(s.as_row(a), s.as_row(b))
    assert s.as_row(a).dtype == torch.float32 and s.as_row(a).shape == (len(s.axis_names),)


def test_the_worker_count_does_not_change_the_draws() -> None:
    s = ThetaPriorSampler(_PRIOR)
    keys = [(f"file{i}", i) for i in range(8)]
    one_worker = [s.draw(_gen(hash((k, 0)) % 2**31), epoch=1) for k in keys]
    two_workers = [s.draw(_gen(hash((k, 0)) % 2**31), epoch=1) for k in keys[::-1]][::-1]
    assert one_worker == two_workers


def test_empirical_regime_mass_matches_the_analytic_mass_within_a_binomial_bound() -> None:
    s = ThetaPriorSampler(_PRIOR)
    n, g = 4000, _gen(0)
    hits = sum(1 for _ in range(n) if s.draw(g, epoch=0).levels[TwinSeverityAxis.MOTION] < 2.0)
    p = s.analytic_mass(0)["motion"]["mild"]
    assert p == pytest.approx(0.5)
    assert abs(hits - n * p) <= 4 * math.sqrt(n * p * (1 - p))


def test_the_knob_is_restored_after_at_theta() -> None:
    sim = DigitalTwinSimulator(im_size=(16, 16), enable_b0=True)
    before = sim.b0_strength
    draw = ThetaDraw(levels={TwinSeverityAxis.B0: 1.5}, acceleration=None, epoch=0)
    with at_theta(sim, draw):
        assert sim.b0_strength == pytest.approx(before * 1.5)
    assert sim.b0_strength == before


def test_the_knob_is_restored_when_the_block_raises_on_a_twin_provider() -> None:
    provider = TwinProvider(KwargsTwinBuild({"enable_b0": True}), size=(16, 16))
    twin = provider.for_size((16, 16))
    before = twin.b0_strength
    draw = ThetaDraw(levels={TwinSeverityAxis.B0: 1.5}, acceleration=None, epoch=0)
    with pytest.raises(_BoomError), at_theta(provider, draw):
        raise _BoomError
    assert twin.b0_strength == before


def test_a_draw_naming_an_axis_the_twin_does_not_read_raises() -> None:
    sim = SimpleNamespace()
    draw = ThetaDraw(levels={TwinSeverityAxis.GIBBS: 1.5}, acceleration=None, epoch=0)
    with pytest.raises(ValueError, match="gibbs"), at_theta(sim, draw):
        pass
