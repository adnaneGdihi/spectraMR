r"""The Noisier2Noise correction makes Robust SSDU unbiased where SSDU is not.

Per k-space location on the lines the network input carries: ``y = k0 + n`` with
``n ~ CN(0, s^2)``, ``y~ = y + n~`` with ``n~ ~ CN(0, a^2 s^2)``. Robust SSDU scores
``f(y~)`` against ``y`` there, so ``f`` converges to ``E[y | y~]``, which still
contains ``E[n | y~]``; the correction ``((1+a^2) f - y~) / a^2`` removes it.

"Unbiased" is tested as conditional unbiasedness, ``E[k_hat - k0 | y~] = 0``: for a
linear estimate of a Gaussian that is orthogonality of the error to ``y~``, which a
regression coefficient measures. An unconditional mean would not separate the two
estimators -- both are zero-mean here.
"""

from __future__ import annotations

import math

import pytest
import torch

from spectramr.infrastructure.training.strategies.robust_ssdu import (
    noisier2noise_correct,
    robust_loss_weights,
    split_acquired_mask,
)
from spectramr.infrastructure.training.strategies.ssdu_strategy import inject_noisier_kspace

ALPHA = 0.75
SIGMA = 0.5
TAU = 1.0
N = 200_000


def _draw(seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(k0, y, y~)`` for N independent locations, all on the acquired support."""
    g = torch.Generator().manual_seed(seed)
    k0 = (TAU / math.sqrt(2.0)) * torch.complex(
        torch.randn(1, 1, 1, N, generator=g), torch.randn(1, 1, 1, N, generator=g)
    )
    acquired = torch.ones(1, 1, 1, N)
    y = inject_noisier_kspace(k0, acquired, SIGMA, generator=g)
    y_tilde = inject_noisier_kspace(y, acquired, ALPHA * SIGMA, generator=g)
    return k0, y, y_tilde


def _slope(error: torch.Tensor, regressor: torch.Tensor) -> float:
    """Least-squares coefficient of ``error`` on ``regressor``: 0 iff orthogonal."""
    return float((error * regressor.conj()).sum().real / regressor.abs().pow(2).sum())


def _fit_robust_loss(y: torch.Tensor, y_tilde: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    """The linear ``f(y~) = w y~`` that minimises Robust SSDU's weighted loss."""
    weights = robust_loss_weights(lam, torch.ones_like(lam), ALPHA).pow(2)
    w = (weights * y * y_tilde.conj()).sum() / (weights * y_tilde.abs().pow(2)).sum()
    return w * y_tilde


def test_the_oracle_conditional_mean_is_corrected_exactly() -> None:
    """With k0 known, E[y | y~] = k0 + (y~ - k0)/(1+a^2), and the correction is k0."""
    k0, _, y_tilde = _draw()
    f_star = k0 + (y_tilde - k0) / (1.0 + ALPHA**2)
    lam = torch.ones(1, 1, 1, N)
    corrected = noisier2noise_correct(f_star, y_tilde, lam, ALPHA)
    assert torch.allclose(corrected, k0, atol=1e-4)
    assert not torch.allclose(f_star, k0, atol=1e-2), "the uncorrected estimate is noisy"


def test_the_corrected_estimate_is_unbiased_on_the_input_lines_and_the_raw_one_is_not() -> None:
    """The planted Gaussian case the correction exists for.

    Trained through the weighted loss, ``f`` recovers E[y | y~] with coefficient
    (t^2+s^2)/(t^2+(1+a^2)s^2); corrected, it is E[k0 | y~] = t^2/(t^2+(1+a^2)s^2).
    """
    k0, y, y_tilde = _draw(1)
    lam = torch.ones(1, 1, 1, N)
    raw = _fit_robust_loss(y, y_tilde, lam)
    corrected = noisier2noise_correct(raw, y_tilde, lam, ALPHA)

    raw_bias = _slope(raw - k0, y_tilde)
    corrected_bias = _slope(corrected - k0, y_tilde)
    expected_raw = SIGMA**2 / (TAU**2 + (1 + ALPHA**2) * SIGMA**2)
    assert abs(corrected_bias) < 0.01, corrected_bias
    assert raw_bias == pytest.approx(expected_raw, abs=0.01)


def test_a_misspecified_alpha_leaves_a_bias() -> None:
    """Red if the factor or the alpha it is given is wrong: the correction is not generic."""
    k0, y, y_tilde = _draw(2)
    lam = torch.ones(1, 1, 1, N)
    raw = _fit_robust_loss(y, y_tilde, lam)
    wrong = noisier2noise_correct(raw, y_tilde, lam, 2.0 * ALPHA)
    assert abs(_slope(wrong - k0, y_tilde)) > 0.05


def test_the_correction_leaves_lines_the_input_did_not_carry() -> None:
    predicted = torch.randn(1, 1, 4, 4, dtype=torch.complex64)
    network_input = torch.randn(1, 1, 4, 4, dtype=torch.complex64)
    mask = torch.zeros(1, 1, 4, 4)
    mask[..., ::2, :] = 1.0
    out = noisier2noise_correct(predicted, network_input, mask, ALPHA)
    assert torch.equal(out[..., 1::2, :], predicted[..., 1::2, :])
    expected = ((1 + ALPHA**2) * predicted - network_input) / ALPHA**2
    assert torch.allclose(out[..., ::2, :], expected[..., ::2, :])


def test_the_loss_weights_follow_eq_35() -> None:
    acquired = torch.tensor([[[[1.0, 1.0, 1.0, 0.0]]]])
    lam = torch.tensor([[[[1.0, 0.0, 1.0, 0.0]]]])
    weights = robust_loss_weights(lam, acquired, ALPHA)
    on_lambda = (1 + ALPHA**2) / ALPHA**2
    assert torch.allclose(weights, torch.tensor([[[[on_lambda, 1.0, on_lambda, 0.0]]]]))


@pytest.mark.parametrize("alpha", [0.0, -1.0])
def test_a_non_positive_alpha_raises(alpha: float) -> None:
    with pytest.raises(ValueError, match="alpha > 0"):
        robust_loss_weights(torch.ones(1), torch.ones(1), alpha)
    with pytest.raises(ValueError, match="alpha > 0"):
        noisier2noise_correct(torch.ones(1), torch.ones(1), torch.ones(1), alpha)


def test_the_committed_coil_shape_colours_the_injection() -> None:
    """Eq. 29 needs the injected noise distributed as alpha times the measurement noise;
    M4Raw's coil noise is correlated, so a white draw left the correction approximate."""
    from spectramr.infrastructure.physics.coil_noise_model import injection_coil_factor

    factor = injection_coil_factor("committed_m4raw")
    shape = factor @ factor.conj().T
    assert float(shape.diagonal().real.sum()) == pytest.approx(4.0, rel=1e-5)
    y = torch.zeros(4000, 4, 4, 4, dtype=torch.complex64)
    acquired = torch.ones(1, 1, 4, 4)
    gen = torch.Generator().manual_seed(0)
    coloured = inject_noisier_kspace(y, acquired, 0.1, generator=gen, coil_factor=factor)
    draws = coloured.permute(1, 0, 2, 3).reshape(4, -1)
    empirical = draws @ draws.conj().T / draws.shape[1]
    assert float((empirical - 0.01 * shape).abs().max()) < 0.02 * 0.01 * 4
    # Planted: the white draw has no coil correlation.
    white = inject_noisier_kspace(y, acquired, 0.1, generator=torch.Generator().manual_seed(0))
    wd = white.permute(1, 0, 2, 3).reshape(4, -1)
    white_cov = wd @ wd.conj().T / wd.shape[1]
    off = ~torch.eye(4, dtype=torch.bool)
    assert float(shape[off].abs().max()) > 5 * float(white_cov[off].abs().max() / 0.01)


def test_a_mismatched_coil_factor_raises() -> None:
    y = torch.zeros(1, 2, 4, 4, dtype=torch.complex64)
    with pytest.raises(ValueError, match="does not match the 2 coils"):
        inject_noisier_kspace(
            y, torch.ones(1, 1, 4, 4), 0.1, coil_factor=torch.eye(4, dtype=torch.complex64)
        )


def test_the_module_does_not_claim_the_p_weight_is_one() -> None:
    """PAPER: Omega is drawn per slice, so P is about 13.7 off the ACS lines and Claim 3 does not hold."""
    from spectramr.infrastructure.training.strategies import robust_ssdu

    assert "is 1 here" not in (robust_ssdu.__doc__ or "")
    assert "Claim 3" in (robust_ssdu.__doc__ or "")


# --- the Lambda/Theta split (SPEC-LIFECYCLE-001 S1-S3) ----------------------------------------


def _split_before_s1(acquired_mask: torch.Tensor, theta_fraction: float, generator: torch.Generator):
    """The split as it stood before S1-S3: no shape guard, one split, uniform keys."""
    acq = (acquired_mask > 0).to(acquired_mask.dtype)
    flat = acq.reshape(acq.shape[0] if acq.dim() >= 3 else 1, -1)
    key = torch.rand(flat.shape, generator=generator).to(acq.device)
    key = torch.where(flat > 0, key, torch.full_like(key, float("inf")))
    rank = key.argsort(dim=1).argsort(dim=1)
    n_theta = torch.round(theta_fraction * flat.sum(dim=1, keepdim=True))
    theta = ((rank < n_theta) & (flat > 0)).to(acq.dtype).reshape(acq.shape)
    return acq - theta, theta


@pytest.mark.parametrize("shape", [(3, 1, 16, 24), (5, 16, 24), (16, 24), (2, 1, 1, 7)])
def test_the_default_split_and_its_stream_are_bit_identical_to_the_one_before_s1(shape) -> None:
    """Existing arms run ``num_masks: 1`` and uniform density: their draws must not move."""
    acquired = (torch.rand(shape, generator=torch.Generator().manual_seed(7)) > 0.5).float()
    before, default, one = (torch.Generator().manual_seed(3) for _ in range(3))
    for _ in range(3):  # the generator state after each call has to agree as well
        lam_ref, theta_ref = _split_before_s1(acquired, 0.4, before)
        lam, theta = split_acquired_mask(acquired, 0.4, default)
        lams, thetas = split_acquired_mask(acquired, 0.4, one, num_splits=1, acs_lines=0)
        assert torch.equal(theta, theta_ref) and torch.equal(lam, lam_ref)
        assert thetas.shape == (1, *shape) and torch.equal(thetas[0], theta_ref)
        assert torch.equal(lams[0], lam_ref)


def test_a_per_coil_split_rewards_reading_coil_correlated_noise_and_is_refused() -> None:
    """Prop. 2: with coils of one location on both sides, the hold-out loss prefers a noise copy."""
    batch, coils, h, w, rho = 64, 4, 16, 24, 0.6
    g = torch.Generator().manual_seed(0)
    cov = (1 - rho) * torch.eye(coils) + rho * torch.ones(coils, coils)
    white = torch.complex(
        torch.randn(batch, coils, h, w, generator=g), torch.randn(batch, coils, h, w, generator=g)
    ) / math.sqrt(2.0)
    factor = torch.linalg.cholesky(cov).to(white.dtype)
    noise = torch.einsum("ij,bjhw->bihw", factor, white)  # y = n: the true signal is zero

    def hold_out(lam: torch.Tensor, theta: torch.Tensor) -> tuple[float, float]:
        """Hold-out loss of the correct answer (zero) and of ``rho * mean(input coils)``."""
        seen = (noise * lam).sum(1, keepdim=True) / lam.sum(1, keepdim=True).clamp_min(1)
        copy = (rho * seen).expand_as(noise)
        score = lambda pred: float(((pred - noise).abs().pow(2) * theta).sum() / theta.sum())  # noqa: E731
        return score(torch.zeros_like(noise)), score(copy)

    lam, theta = _split_before_s1(torch.ones(batch, coils, h, w), 0.4, g)
    mixed = ((theta.sum(1) > 0) & (theta.sum(1) < coils)).float().mean()
    truth, copy = hold_out(lam, theta)
    assert mixed > 0.5, "the per-coil split did not separate coils at one location"
    assert copy < 0.75 * truth, "planted: the noise copy must beat the truth on a per-coil split"

    lam, theta = split_acquired_mask(torch.ones(batch, 1, h, w), 0.4, g)
    truth, copy = hold_out(lam.expand_as(noise), theta.expand_as(noise))
    assert copy == truth, "a location-wise split leaves the input no coil of a held-out location"

    for bad in (torch.ones(batch, coils, h, w), torch.ones(2, coils, 1, h, w)):
        with pytest.raises(ValueError, match=r"per-coil mask.*Prop\. 2"):
            split_acquired_mask(bad, 0.4, g)


def test_k_splits_hold_the_exact_count_and_each_theta_is_disjoint_from_its_own_lambda() -> None:
    acquired = torch.zeros(4, 1, 16, 24)
    acquired[..., ::2] = 1.0
    acquired[0, ..., ::4] = 0.0  # a different count per sample
    lams, thetas = split_acquired_mask(
        acquired, 0.4, torch.Generator().manual_seed(0), num_splits=5
    )
    assert thetas.shape == (5, 4, 1, 16, 24)
    assert torch.equal(lams + thetas, acquired.expand_as(thetas))
    assert float((lams * thetas).sum()) == 0.0
    expected = torch.round(0.4 * acquired.flatten(1).sum(1))
    assert torch.equal(thetas.flatten(2).sum(2), expected.expand(5, 4))
    # What the deleted single-forward path scored: a later Theta lies mostly inside Lambda_0.
    assert float((thetas[1] * lams[0]).sum() / thetas[1].sum()) > 0.4
    with pytest.raises(ValueError, match="num_splits"):
        split_acquired_mask(acquired, 0.4, num_splits=0)


def test_the_gaussian_density_matches_the_two_point_closed_form() -> None:
    """Two acquired points, one held out: P(centre) = w_c / (w_c + w_e) with w = exp(-r^2/2s^2)."""
    std, n = 0.5, 100_000
    acquired = torch.zeros(n, 1, 1, 8)
    acquired[..., 4] = 1.0  # the centred DC column, r = 0
    acquired[..., 7] = 1.0  # r = 3 / 4 of the half-axis
    _, theta = split_acquired_mask(
        acquired,
        0.5,
        torch.Generator().manual_seed(1),
        split_density="gaussian",
        split_density_std=std,
    )
    expected = 1.0 / (1.0 + math.exp(-(0.75**2) / (2 * std**2)))
    assert float(theta[..., 4].mean()) == pytest.approx(expected, abs=0.006)  # 4 standard errors
    assert torch.equal(theta.flatten(1).sum(1), torch.ones(n))


def test_the_gaussian_density_keeps_the_exact_count_where_its_weight_underflows() -> None:
    acquired = torch.ones(2, 1, 64, 96)
    lam, theta = split_acquired_mask(
        acquired, 0.4, torch.Generator().manual_seed(0), split_density="gaussian", split_density_std=0.02
    )
    assert torch.equal(theta.flatten(1).sum(1), torch.full((2,), float(round(0.4 * 64 * 96))))
    assert torch.equal(lam + theta, acquired)
    # Non-square: the held-out set is centred on (H // 2, W // 2), not on a swapped axis pair.
    rows, cols = theta[0, 0].nonzero(as_tuple=True)
    assert abs(float(rows.float().mean()) - 32) < 1.0 and abs(float(cols.float().mean()) - 48) < 1.0


def test_the_density_knobs_raise_on_an_unknown_or_unread_value() -> None:
    acquired = torch.ones(1, 1, 8, 8)
    with pytest.raises(ValueError, match="'uniform' or 'gaussian'"):
        split_acquired_mask(acquired, 0.4, split_density="poisson")
    with pytest.raises(ValueError, match="split_density_std > 0"):
        split_acquired_mask(acquired, 0.4, split_density="gaussian")
    with pytest.raises(ValueError, match="read only by"):
        split_acquired_mask(acquired, 0.4, split_density_std=0.3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_a_cuda_split_queues_its_key_copy_and_matches_the_cpu_draw():
    mask = (torch.rand(4, 1, 32, 16, generator=torch.Generator().manual_seed(0)) > 0.5).float()
    want = split_acquired_mask(mask, 0.4, generator=torch.Generator().manual_seed(7))
    cuda_mask = mask.cuda()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = split_acquired_mask(cuda_mask, 0.4, generator=torch.Generator().manual_seed(7))
    finally:
        torch.cuda.set_sync_debug_mode("default")
    for g, w in zip(got, want, strict=True):
        assert torch.equal(g.cpu(), w)


def _keyed(seeds: list[int]) -> list[torch.Generator]:
    return [torch.Generator().manual_seed(s) for s in seeds]


def test_sample_generators_make_a_samples_split_independent_of_its_batch() -> None:
    acq = torch.zeros(4, 1, 8, 16)
    acq[..., ::2] = 1.0
    lam4, theta4 = split_acquired_mask(
        acq, 0.4, sample_generators=_keyed([10, 11, 12, 13]), num_splits=2
    )
    for i in range(4):
        lam1, theta1 = split_acquired_mask(
            acq[i : i + 1], 0.4, sample_generators=_keyed([10 + i]), num_splits=2
        )
        assert torch.equal(theta4[:, i : i + 1], theta1)
        assert torch.equal(lam4[:, i : i + 1], lam1)
        assert int(theta1[0].sum()) == round(0.4 * int(acq[i].sum()))
    assert not torch.equal(theta4[:, 0], theta4[:, 1]), "different samples draw different splits"
    assert not torch.equal(theta4[0], theta4[1]), "the K masks of one sample differ"


def test_sample_generators_need_one_per_sample_and_no_batch_generator() -> None:
    acq = torch.ones(2, 1, 4, 4)
    with pytest.raises(ValueError, match="one generator per sample"):
        split_acquired_mask(acq, 0.4, sample_generators=_keyed([1]))
    with pytest.raises(ValueError, match="one generator per sample"):
        split_acquired_mask(
            acq, 0.4, generator=torch.Generator(), sample_generators=_keyed([1, 2])
        )


def test_sample_generators_make_a_samples_noise_independent_of_its_batch() -> None:
    y = torch.randn(4, 3, 8, 8, dtype=torch.complex64)
    acq = torch.ones(4, 1, 8, 8)
    batch = inject_noisier_kspace(y, acq, 0.3, sample_generators=_keyed([10, 11, 12, 13]))
    swapped = inject_noisier_kspace(y[[2, 0]], acq[:2], 0.3, sample_generators=_keyed([12, 10]))
    for i in range(4):
        alone = inject_noisier_kspace(
            y[i : i + 1], acq[:1], 0.3, sample_generators=_keyed([10 + i])
        )
        assert torch.equal(batch[i : i + 1], alone)
    assert torch.equal(swapped[0], batch[2]) and torch.equal(swapped[1], batch[0])
    assert not torch.equal(batch[0] - y[0], batch[1] - y[1]), "samples draw different noise"


def test_noise_sample_generators_need_one_per_sample_and_no_batch_generator() -> None:
    y, acq = torch.zeros(2, 1, 4, 4, dtype=torch.complex64), torch.ones(2, 1, 4, 4)
    with pytest.raises(ValueError, match="one generator per sample"):
        inject_noisier_kspace(y, acq, 0.3, sample_generators=_keyed([1]))
    with pytest.raises(ValueError, match="one generator per sample"):
        inject_noisier_kspace(
            y, acq, 0.3, generator=torch.Generator(), sample_generators=_keyed([1, 2])
        )


def test_split_ranks_keys_through_spectramr_io_like_torch() -> None:
    from spectramr.infrastructure.training.strategies.robust_ssdu import split_acquired_mask
    from tests.utils.select_spy import observe_select

    acq = (torch.rand(2, 16, 16, generator=torch.Generator().manual_seed(3)) > 0.5).float()
    with observe_select() as calls:
        lam, theta = split_acquired_mask(acq, 0.4, torch.Generator().manual_seed(9))
    assert calls == ["select:argsort", "select:argsort"]
    assert torch.equal(lam + theta, acq)
    n_acq = acq.flatten(1).sum(1)
    assert torch.equal(theta.flatten(1).sum(1), torch.round(0.4 * n_acq))
