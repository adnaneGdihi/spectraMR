"""The registered quantitative losses equal the strategies' former inline formulas, bit for bit."""

import torch

from spectramr.models.losses import quantitative_strategy_losses as qsl
from spectramr.models.losses.registry import create_loss


def _rand(*shape, seed):
    return torch.rand(shape, generator=torch.Generator().manual_seed(seed))


def _same(name, inline, inputs, *args, **kwargs):
    a = [x.clone().requires_grad_() for x in inputs]
    b = [x.clone().requires_grad_() for x in inputs]
    got = create_loss(name)(*a, *args, **kwargs)
    want = inline(*b, *args, **kwargs)
    assert torch.equal(got, want)
    got.sum().backward()
    want.sum().backward()
    for x, y in zip(a, b, strict=True):
        assert (x.grad is None) == (y.grad is None)
        assert x.grad is None or torch.equal(x.grad, y.grad)


def test_noise_gated_anchor_l1():
    _same(
        "noise_gated_anchor_l1",
        lambda e, x, m, b: (b * (m * (e - x)).abs()).mean(),
        [
            _rand(2, 1, 5, 5, seed=1),
            _rand(2, 1, 5, 5, seed=2),
            (_rand(2, 1, 5, 5, seed=3) > 0.5).float(),
            _rand(2, 1, 1, 1, seed=4),
        ],
    )


def test_weighted_residual_mean():
    _same(
        "weighted_residual_mean",
        lambda r, w: (w * r).sum() / w.sum().clamp_min(1.0),
        [_rand(2, 2, 6, 6, seed=1), _rand(2, 2, 6, 6, seed=2)],
    )


def test_task_uncertainty_weighting():
    _same(
        "task_uncertainty_weighting",
        lambda loss, s, h: 0.5 * torch.exp(-2.0 * s) * loss + s * h,
        [_rand(1, seed=i).squeeze() for i in range(3)],
    )


def test_relative_kspace_residual():
    def inline(p, m):
        def norm(x):
            return x.abs().square().sum((-3, -2, -1)).clamp_min(1e-18).sqrt()

        return norm(p - m) / norm(m)

    k = [
        torch.complex(_rand(2, 3, 4, 6, 6, seed=i), _rand(2, 3, 4, 6, 6, seed=i + 5))
        for i in (1, 2)
    ]
    _same("relative_kspace_residual", inline, k)


def test_repetition_power_residual():
    def inline(r, x, y, p, gain2=None, signal_floor=3.0):
        p4 = p.view(-1, 1, 1, 1)
        w = (x > signal_floor).to(r.dtype)
        r2 = r * r
        num = (r2 * (x**2 - p4) * w).flatten(1).sum(1)
        g2 = (num / (r2 * r2 * w).flatten(1).sum(1).clamp_min(1e-12)).view(-1, 1, 1, 1)
        resid = (g2 * r * r - (y**2 - p4)) * w
        scale = 2.0 * (x * x - p4).clamp_min(signal_floor**2).sqrt()
        return (resid / scale).pow(2).sum() / w.sum().clamp_min(1.0)

    inputs = [10 * _rand(2, 1, 8, 8, seed=i) for i in (1, 2, 3)] + [_rand(2, seed=4)]
    _same("repetition_power_residual", inline, inputs)


def test_gain_ratio_prior():
    def inline(g, med, std, weight):
        g = g.clamp_min(1e-12)
        ratio = torch.log(g[:, 1:]) - torch.log(g[:, :1])
        return weight * ((ratio - med) / std).pow(2).sum(1).mean()

    _same(
        "gain_ratio_prior",
        inline,
        [_rand(4, 3, seed=1), _rand(2, seed=2), 0.1 + _rand(2, seed=3)],
        0.3,
    )


def test_super_nyquist_decorrelation():
    _same(
        "super_nyquist_decorrelation",
        lambda rho, bands: (1.0 - rho[:, list(bands)]).mean(),
        [_rand(3, 6, seed=1)],
        (3, 4, 5),
    )


def test_power_residual_is_the_one_the_strategy_module_reads():
    from spectramr.infrastructure.training.strategies import qmap_rep_split

    assert qmap_rep_split.power_residual is qsl.power_residual
