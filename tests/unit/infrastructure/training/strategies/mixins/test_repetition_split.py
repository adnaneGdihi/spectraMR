"""The strategy-side ``r2r`` / ``nullspace_r2r`` split (RULING M8f), which replaced the loaders'.

The halves are equal in distribution to what the loaders computed: given a generator in the
same state the split is the physics owners' (``M4RawNoiseSampler.recorrupt``,
``coil_split_r2r.split_kspace``), which the data side called, divided by the k-space scale;
the masks partition; the expectation identities hold; the draws are keyed on the run seed,
role, pass and operation. Every refusal is planted.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from spectramr.core.metrics.coil_manifold import as_interleaved
from spectramr.core.seeding import SeedPlan, active_plan, install_plan
from spectramr.infrastructure.physics.coil_split_r2r import split_kspace, whitener
from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance
from spectramr.infrastructure.physics.m4raw_noise_sampler import M4RawNoiseSampler
from spectramr.infrastructure.training.strategies.mixins.repetition_split import (
    OPERATIONS,
    RepetitionSplit,
    SplitSpec,
    resolve_split,
)
from spectramr.infrastructure.training.strategies.rng_streams import run_plan

B, C, H, W = 2, 4, 8, 6
SCALE = torch.tensor([3.0, 0.5])


@pytest.fixture(autouse=True)
def plan():
    before = active_plan()
    install_plan(SeedPlan(master=11, split=23))
    yield
    install_plan(before)


def _data(**kw):
    base = {
        "target_mode": "r2r",
        "n2n_pairing": "ordered",
        "r2r_alpha": 1.0,
        "r2r_covariance_source": "committed",
        "r2r_split_angle_deg": 45.0,
        "r2r_whitening": "committed",
    }
    return SimpleNamespace(**{**base, **kw})


def _kspace(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(B, C, H, W, generator=g, dtype=torch.complex64)
    k[..., [0, W - 1]] = 0  # columns the scanner did not acquire
    return k


def _maps(seed: int = 1) -> torch.Tensor:
    maps = torch.randn(
        B, C, H, W, generator=torch.Generator().manual_seed(seed), dtype=torch.complex64
    )
    maps[:, :, 0, :] = 0  # outside the ESPIRiT support: the mean direction
    return maps


def _batch(maps=None, covariance=None) -> dict:
    batch = {"kspace_scale": SCALE.clone()}
    if maps is not None:
        batch["sensitivity_complex"] = maps
    if covariance is not None:
        batch["noise_covariance"] = covariance
    return batch


def _complex(x: torch.Tensor) -> torch.Tensor:
    return torch.complex(x[:, 0::2], x[:, 1::2])


def _stream(mode: str, pass_index: int) -> torch.Generator:
    return run_plan().generator(
        "strategy_split", f"{OPERATIONS[mode]}|role=train|pass={pass_index}"
    )


def _cov(seed: int) -> torch.Tensor:
    a = torch.randn(C, C, generator=torch.Generator().manual_seed(seed), dtype=torch.complex128)
    return a @ a.conj().T + torch.eye(C, dtype=torch.complex128)


def _split(spec: SplitSpec, y: torch.Tensor, batch: dict, pass_index: int = 0):
    first, second = RepetitionSplit(spec).split(
        as_interleaved(y / SCALE.view(-1, 1, 1, 1)), batch, pass_index=pass_index
    )
    return _complex(first), _complex(second)


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_r2r_is_the_samplers_recorruption_over_the_scale(alpha):
    y = _kspace()
    spec = resolve_split(_data(r2r_alpha=alpha))
    got = _split(spec, y, _batch())
    support = y.abs().sum(dim=(0, 1, 2)) > 0
    want = M4RawNoiseSampler(alpha=alpha).recorrupt(y, support, generator=_stream("r2r", 0))
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w / SCALE.view(-1, 1, 1, 1), rtol=1e-5, atol=1e-5)


def test_r2r_self_calibrated_draws_from_each_scans_covariance():
    y, covs = _kspace(), torch.stack([_cov(5), _cov(6)])
    own = _split(
        resolve_split(_data(r2r_covariance_source="self_calibrated")), y, _batch(covariance=covs)
    )
    committed = _split(resolve_split(_data()), y, _batch())
    # Same white draws, so each scan's z is its factor times the committed factor's inverse.
    l_c = torch.linalg.cholesky(single_repetition_covariance(dtype=torch.complex128))
    for b in range(B):
        mix = torch.linalg.cholesky(covs[b]) @ torch.linalg.inv(l_c)
        z_c = (committed[0][b] - committed[1][b]).to(torch.complex128) / 2
        z_own = (own[0][b] - own[1][b]).to(torch.complex128) / 2
        want = torch.einsum("ij,jhw->ihw", mix, z_c)
        torch.testing.assert_close(z_own, want, rtol=1e-4, atol=1e-5)
    yn = y / SCALE.view(-1, 1, 1, 1)
    torch.testing.assert_close((own[0] + own[1]) / 2, yn, rtol=1e-5, atol=1e-5)


def test_the_r2r_noise_has_the_declared_covariance_in_model_units():
    y = torch.zeros(B, C, 64, 64, dtype=torch.complex64) + 1.0
    spec = resolve_split(_data())
    first, second = RepetitionSplit(spec).split(as_interleaved(y), _batch(), pass_index=0)
    z = (_complex(first) - _complex(second)) / 2.0  # alpha + 1 / alpha = 2
    sigma = single_repetition_covariance().to(torch.complex128)
    for b in range(B):
        zb = z[b].reshape(C, -1).to(torch.complex128)
        empirical = zb @ zb.conj().T / zb.shape[1]
        expected = sigma / float(SCALE[b]) ** 2
        tol = 0.06 * float(expected.diagonal().real.max())
        assert torch.allclose(empirical, expected, atol=tol), b


@pytest.mark.parametrize("whitening", ["committed", "none", "self_calibrated"])
@pytest.mark.parametrize("angle", [45.0, 20.0])
def test_nullspace_is_split_kspace_over_the_scale(whitening, angle):
    y, maps, cov = _kspace(), _maps(), _cov(7)
    spec = resolve_split(
        _data(target_mode="nullspace_r2r", r2r_whitening=whitening, r2r_split_angle_deg=angle)
    )
    covariance = cov.expand(B, C, C).to(torch.complex64) if whitening == "self_calibrated" else None
    got = _split(spec, y, _batch(maps=maps, covariance=covariance))
    source = {"none": None, "committed": single_repetition_covariance(), "self_calibrated": cov}
    support = y.abs().sum(dim=(0, 1, 2)) > 0
    want = split_kspace(
        y,
        maps,
        support,
        whitening=whitener(source[whitening], C),
        angle_deg=angle,
        generator=_stream("nullspace_r2r", 0),
    )
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w / SCALE.view(-1, 1, 1, 1), rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mode", ["r2r", "nullspace_r2r"])
def test_both_halves_are_zero_exactly_outside_the_acquired_columns(mode):
    y = _kspace()
    spec = resolve_split(_data(target_mode=mode))
    for half in _split(spec, y, _batch(maps=_maps())):
        assert torch.equal(half[..., [0, W - 1]], torch.zeros_like(half[..., [0, W - 1]]))
        assert bool((half[..., 1 : W - 1].abs() > 0).all())


def test_the_r2r_halves_recombine_to_the_measurement():
    y = _kspace()
    alpha = 0.5
    first, second = _split(resolve_split(_data(r2r_alpha=alpha)), y, _batch())
    recombined = (first + alpha**2 * second) / (1 + alpha**2)
    torch.testing.assert_close(recombined, y / SCALE.view(-1, 1, 1, 1), rtol=1e-5, atol=1e-5)


def test_the_nullspace_halves_have_the_signal_in_expectation():
    """``E[y_1] = E[y_2]`` over the null direction: both carry the clean rank-one component."""
    maps = _maps()
    image = torch.randn(
        B, 1, H, W, generator=torch.Generator().manual_seed(3), dtype=torch.complex64
    )
    from spectramr.infrastructure.physics.fft_ops import fft2c

    y = fft2c(maps * image)  # noiseless: the coil vector lies along the map direction
    spec = resolve_split(_data(target_mode="nullspace_r2r", r2r_whitening="none"))
    first, second = _split(spec, y, _batch(maps=maps))
    torch.testing.assert_close(first, second, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("mode", ["r2r", "nullspace_r2r"])
def test_draws_are_keyed_on_seed_role_pass_and_operation(mode):
    y, maps = _kspace(), _maps()
    spec = resolve_split(_data(target_mode=mode))
    a = _split(spec, y, _batch(maps=maps), pass_index=0)[0]
    b = _split(spec, y, _batch(maps=maps), pass_index=0)[0]
    c = _split(spec, y, _batch(maps=maps), pass_index=1)[0]
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    install_plan(SeedPlan(master=11, split=24))
    assert not torch.equal(a, _split(spec, y, _batch(maps=maps), pass_index=0)[0])


def test_a_split_keeps_the_torchio_depth_layout():
    y = _kspace()
    x = as_interleaved(y).unsqueeze(-1)
    first, second = RepetitionSplit(resolve_split(_data())).split(x, _batch(), pass_index=0)
    assert first.shape == second.shape == x.shape


def test_a_target_that_is_not_a_split_resolves_to_none():
    assert resolve_split(_data(target_mode="phase_aligned_mean", n2n_pairing=None)) is None


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"n2n_pairing": "random_pair"}, "ordered"),
        ({"n2n_pairing": None}, "ordered"),
        ({"r2r_alpha": 0.0}, "alpha must be > 0"),
        ({"r2r_alpha": math.nan}, "alpha must be > 0"),
        ({"r2r_covariance_source": "fitted"}, "Unknown r2r_covariance_source"),
        ({"target_mode": "nullspace_r2r", "r2r_whitening": "diag"}, "Unknown r2r_whitening"),
        ({"target_mode": "nullspace_r2r", "r2r_split_angle_deg": 90.0}, r"outside \(0, 90\)"),
    ],
)
def test_planted_refusals(kw, match):
    with pytest.raises(ValueError, match=match):
        resolve_split(_data(**kw))


def test_a_split_without_a_scale_raises():
    with pytest.raises(ValueError, match="kspace_scale"):
        RepetitionSplit(resolve_split(_data())).split(as_interleaved(_kspace()), {}, pass_index=0)


def test_a_nullspace_split_without_maps_raises():
    spec = resolve_split(_data(target_mode="nullspace_r2r"))
    with pytest.raises(ValueError, match="coil sensitivity maps"):
        RepetitionSplit(spec).split(as_interleaved(_kspace()), _batch(), pass_index=0)


def test_a_non_positive_covariance_raises():
    spec = resolve_split(_data(r2r_covariance_source="self_calibrated"))
    bad = -torch.eye(C, dtype=torch.complex64).expand(B, C, C)
    with pytest.raises(RuntimeError, match="positive definite"):
        RepetitionSplit(spec).split(as_interleaved(_kspace()), _batch(covariance=bad), pass_index=0)


def test_the_record_names_the_strategy_as_owner():
    record = resolve_split(_data()).record()
    assert record["owner"] == "strategy" and record["target_mode"] == "r2r"


def test_the_whiteners_run_spectramr_io_eigh_and_equal_the_torch_zca(monkeypatch):
    from tests.unit.infrastructure.physics._sio_spy import spy_ops

    cov = torch.stack([_cov(3), _cov(4)])
    spec = resolve_split(_data(target_mode="nullspace_r2r", r2r_whitening="self_calibrated"))
    seen = spy_ops(monkeypatch)
    got = RepetitionSplit(spec)._whiteners(_kspace(), _batch(covariance=cov))
    assert ("linalg:eigh", "cpu") in seen
    w, v = torch.linalg.eigh((cov + cov.conj().transpose(-2, -1)) / 2)
    want = (v * w.rsqrt().to(v.dtype).unsqueeze(-2)) @ v.conj().transpose(-2, -1)
    torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
