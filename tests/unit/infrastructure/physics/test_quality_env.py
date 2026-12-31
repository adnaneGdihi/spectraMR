"""The chain as an environment: axes on and off, descriptors and the gap closed."""

from __future__ import annotations

import pytest
import torch

from spectramr.config.schemas.severity_axes import SeverityAxis
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.physics.quality_env import QualityEnv, chain_links


@pytest.fixture
def env() -> QualityEnv:
    return QualityEnv(
        ["complex_gaussian", "resolution_snr"],
        ["tenengrad_variance", "laplacian_variance"],
        percentile=99.0,
        seed=3,
    )


def _volume() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    y, x = torch.meshgrid(torch.linspace(-1, 1, 48), torch.linspace(-1, 1, 48), indexing="ij")
    return ((x**2 + y**2) < 0.5).float().expand(2, -1, -1) + 0.02 * torch.rand(
        2, 48, 48, generator=g
    )


def test_no_axis_on_is_the_input_and_one_axis_is_not(env: QualityEnv) -> None:
    v = env.prepare(_volume())
    assert torch.equal(env.apply(v, [0, 0], [0.5, 0.5]), v)
    assert env.calls == 0
    assert not torch.equal(env.apply(v, [1, 0], [0.5, 0.5]), v)
    assert env.calls == 1


def test_gap_closed_runs_from_nothing_to_all(env: QualityEnv) -> None:
    source, target = torch.tensor([1.0, 2.0]), torch.tensor([2.0, 2.0])
    assert env.gap_closed(source, source, target).item() == pytest.approx(0.0)
    assert env.gap_closed(target, source, target).item() == pytest.approx(1.0)
    assert env.gap_closed(torch.tensor([9.0, 9.0]), source, target).item() == -1.0


def test_residual_is_the_relative_error_norm() -> None:
    got = QualityEnv.residual(torch.tensor([3.0, 1.0]), torch.tensor([2.0, 4.0]))
    assert got.item() == pytest.approx((0.5**2 + 0.75**2) ** 0.5)


def test_state_carries_both_descriptors_and_their_difference(env: QualityEnv) -> None:
    state = env.state(torch.ones(1, 2), torch.full((1, 2), 3.0))
    assert state.shape == (1, 6)
    assert state[0, 4:].tolist() == pytest.approx([2.0, 2.0])


def test_a_descriptor_of_zero_is_refused(env: QualityEnv) -> None:
    with pytest.raises(ValueError, match="carry nothing"):
        env.describe(torch.zeros(2, 48, 48))


@pytest.mark.parametrize("name", ["sharpness_of_nothing", "psnr"])
def test_an_unmeasurable_descriptor_is_refused_at_build(name: str) -> None:
    with pytest.raises(ValueError, match=r"metric|reference"):
        QualityEnv(["complex_gaussian"], [name], percentile=99.0, seed=0)


RANGES = {
    "gradient_delay": SeverityAxis(start=0.0, end=0.8),
    "rigid_motion": SeverityAxis(start=0.0, end=4.0),
}


def _ranged(ranges=RANGES) -> QualityEnv:
    return QualityEnv(
        ["gradient_delay", "rigid_motion"], ["tenengrad_variance"], percentile=99.0, seed=3,
        severity_axes=ranges,
    )  # fmt: skip


@pytest.mark.parametrize("on", [(1, 0), (0, 1)])
def test_a_stronger_delay_or_motion_moves_the_kspace_further(on) -> None:
    env, v = _ranged(), _volume()
    clean = fft2c(v.to(torch.complex64))
    away = [
        (fft2c(env.apply(v, on, (t, t)).to(torch.complex64)) - clean).abs().norm().item()
        for t in (0.0, 0.25, 1.0)
    ]
    assert away[0] < 1e-3 * clean.abs().norm().item()
    assert away[0] < away[1] < away[2]


def test_the_strength_runs_over_the_configured_range() -> None:
    wide, declared = _ranged(), _ranged({})
    link = chain_links(wide.axes, (1, 1), (0.5, 0.5), wide.ranges)
    assert [wide.ranges[x.axis].physical(0.5) for x in link] == [0.4, 2.0]
    assert link[0].options == {"max_delay_dwell": 0.8} and link[0].theta == pytest.approx(0.5)
    assert not link[1].options and link[1].theta == pytest.approx(0.2)  # of the declared 10 px
    v = _volume()
    # 2 of 4 px is 0.2 of the declared range: the same chain.
    assert torch.equal(wide.apply(v, (0, 1), (0, 0.5)), declared.apply(v, (0, 1), (0, 0.2)))


def test_without_a_range_the_links_are_the_declared_ones() -> None:
    links = chain_links(["complex_gaussian", "gradient_delay"], (1, 1), (0.3, 1.7), {})
    assert [(x.axis, x.theta, dict(x.options)) for x in links] == [
        ("complex_gaussian", 0.3, {}), ("gradient_delay", 1.0, {}),
    ]  # fmt: skip
