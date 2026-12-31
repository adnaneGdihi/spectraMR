"""A chain with frozen steps between its physics axes: order, seeds, and the search around them."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.chain_fitter import apply_chain, fit_chain
from spectramr.infrastructure.physics.mixed_chain import MixedChain
from spectramr.infrastructure.physics.quality_descriptors import measure_attributes


class Affine:
    """``a x + b``; counts its calls."""

    def __init__(self, a, b=0.0):
        self.a, self.b, self.calls = a, b, 0

    def __call__(self, volume, *, seed):
        self.calls += 1
        return self.a * volume + self.b

    def stamp(self):
        return {"step": "affine", "status": "SIMULATED"}


@pytest.fixture
def x():
    return torch.rand(3, 1, 32, 32, generator=torch.Generator().manual_seed(0))


def test_steps_alone_compose_in_the_declared_order(x):
    out = MixedChain([Affine(2.0), Affine(1.0, 3.0)]).apply(x, seed=1)
    assert torch.allclose(out, 2 * x + 3)
    out = MixedChain([Affine(1.0, 3.0), Affine(2.0)]).apply(x, seed=1)
    assert torch.allclose(out, 2 * x + 6)


def test_the_axes_run_as_the_native_chain_on_the_steps_output(x):
    from spectramr.infrastructure.physics.chain_fitter import ChainLink, DegradationChain

    native = DegradationChain([ChainLink("t2star_blur", 0.4), ChainLink("complex_gaussian", 0.3)])
    after = MixedChain([Affine(2.0), "t2star_blur", "complex_gaussian"], [0.4, 0.3]).apply(
        x, seed=7
    )
    assert torch.equal(after, apply_chain(native, 2 * x, seed=8))
    before = MixedChain(["t2star_blur", "complex_gaussian", Affine(2.0)], [0.4, 0.3]).apply(
        x, seed=7
    )
    assert torch.equal(before, 2 * apply_chain(native, x, seed=7))
    assert not torch.allclose(after, before)


def test_the_warm_result_is_only_used_for_its_own_input_and_seed(x):
    step = Affine(2.0)
    chain = MixedChain([step, "t2star_blur"], [0.4])
    cold = chain.apply(x, seed=3)
    chain.warm(x, seed=3)
    calls = step.calls
    assert torch.equal(chain.with_thetas([0.4]).apply(x, seed=3), cold)
    assert step.calls == calls
    chain.with_thetas([0.4]).apply(x.clone(), seed=3)
    chain.with_thetas([0.4]).apply(x, seed=4)
    assert step.calls == calls + 2


def test_the_fit_finds_the_severity_behind_a_frozen_step():
    yy, xx = torch.meshgrid(*[torch.linspace(-1, 1, 48)] * 2, indexing="ij")
    disc = ((xx**2 + yy**2) < 0.6).float() + 0.5 * ((xx - 0.2) ** 2 + yy**2 < 0.1).float()
    volume = disc.expand(3, 48, 48).contiguous()
    keys = ["tenengrad_variance"]
    truth = MixedChain([Affine(1.0, 0.1), "complex_gaussian"], [0.35])
    target = measure_attributes(truth.apply(volume[:, None], seed=0)[:, 0], attributes=keys)
    step = Affine(1.0, 0.1)
    result = fit_chain(
        volume,
        axes=[step, "complex_gaussian"],
        target=target,
        attributes=keys,
        max_evals=40,
        seed=0,
    )
    assert [link.axis for link in result.chain.links] == ["complex_gaussian"]
    assert result.chain.links[0].theta == pytest.approx(0.35, abs=0.03)
    assert step.calls == 1
    entries = result.chain.describe()
    assert entries[0]["learned_step"]["status"] == "SIMULATED"
    assert entries[1]["axis"] == "complex_gaussian"


def test_a_chain_without_a_step_or_with_a_wrong_shape_raises(x):
    with pytest.raises(ValueError, match="is a DegradationChain"):
        MixedChain(["t2star_blur"])
    with pytest.raises(ValueError, match=r"\(S, 1, H, W\)"):
        MixedChain([Affine(1.0)]).apply(x.expand(3, 2, 32, 32), seed=0)
    with pytest.raises(ValueError):
        MixedChain([Affine(1.0), "t2star_blur"], [0.1, 0.2])
