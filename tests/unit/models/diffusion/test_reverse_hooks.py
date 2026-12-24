"""The fixed order DC -> projection -> noise -> bound, and the clamp map each loop gets."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from spectramr.models.diffusion.kspace_process import paired_magnitude
from spectramr.models.diffusion.reverse_bound import bound_estimate
from spectramr.models.diffusion.reverse_hooks import (
    envelope_noise,
    noise_estimator,
    prepare_reverse,
    refine_estimate,
)
from spectramr.models.diffusion.reverse_physics_constants import HOOKED_REVERSE_MODES
from tests.unit.models.diffusion import _reverse_phantom as P

pytestmark = pytest.mark.unit

EPS = 1e-8


@pytest.fixture(scope="module")
def setting():
    proc = P.process(8.0)
    target = P.kspace()
    mask = P.mask(proc)
    return proc, target, target * mask, mask


def _prepared(setting, **kw):
    proc, target, meas, mask = setting
    sampler = P.sampler(P.Oracle(target, proc), "replace_freeze_dc", **kw)
    obs = sampler._observed_support(meas, mask, EPS)
    ctx = prepare_reverse(sampler, meas, obs, eps=EPS)
    plane = paired_magnitude(meas).shape
    measured = (obs.amax(dim=1, keepdim=True) > 0).expand(plane)
    ctx = dataclasses.replace(
        ctx, ceil=ctx.ceil.expand(plane).clone(), write_ceil=ctx.write_ceil.expand(plane).clone()
    )
    return sampler, obs, ctx, measured


def test_hard_dc_leaves_the_measured_bins_unclamped(setting) -> None:
    """The freeze loop included: its whole-plane clamp rewrote acquired bins (#2310)."""
    _, _, ctx, measured = _prepared(setting)
    assert bool(torch.isinf(ctx.write_ceil[measured]).all())
    assert torch.equal(ctx.write_ceil[~measured], ctx.ceil[~measured])


def test_soft_dc_clamps_the_measured_bins_to_the_larger_of_ceil_and_y(setting) -> None:
    _, _, meas, _ = setting
    _, _, ctx, measured = _prepared(setting, dc_method="noise_adaptive")
    own = torch.maximum(ctx.ceil, paired_magnitude(meas))
    assert torch.equal(ctx.write_ceil[measured], own[measured])


def test_fitted_trust_lifts_the_measured_clamp_so_the_disc_survives(setting) -> None:
    _, _, ctx, measured = _prepared(
        setting,
        dc_method="noise_adaptive",
        decay_envelope="per_sample",
        dc_trust="fitted_decay",
    )
    assert ctx.trust is not None and ctx.trust_radius is not None
    assert bool((ctx.write_ceil[measured] >= ctx.ceil[measured]).all())


def test_the_decay_envelope_publishes_its_slope(setting) -> None:
    sampler, _, ctx, _ = _prepared(setting, decay_envelope="per_sample")
    assert ctx.decay is not None
    assert float(sampler.last_decay_slope) == pytest.approx(float(ctx.decay.slope.mean()))
    assert int(sampler.last_decay_unfitted) == 0


def test_an_unfitted_sample_is_counted_and_its_applied_slope_is_zero(setting) -> None:
    """A noise-only slice is bounded at the noise floor with slope 0, and the column stays defined."""
    proc, target, meas, mask = setting
    noise = 1e-3 * torch.randn(meas[1:].shape, generator=torch.Generator().manual_seed(5))
    mixed = torch.cat([meas[:1], noise * mask[1:]])
    sampler, _, ctx, _ = _prepared((proc, target, mixed, mask), decay_envelope="per_sample")
    assert ctx.decay is not None
    assert int(sampler.last_decay_unfitted) == 1
    assert float(ctx.decay.slope[1]) == 0.0
    assert float(sampler.last_decay_slope) == pytest.approx(float(ctx.decay.slope[0]) / 2)


def test_the_bound_runs_after_a_projection_that_inflates(setting) -> None:
    """PLANTED: a projector that multiplies by 100 cannot push a write past the ceiling."""
    _, target, meas, _ = setting
    sampler, obs, ctx, _ = _prepared(setting)
    ctx = dataclasses.replace(ctx, projector=lambda x, o, *, where: 100.0 * x)
    x0 = refine_estimate(sampler, target, meas, obs, ctx, where="test")
    assert float(paired_magnitude(x0).max()) > 50 * float(paired_magnitude(meas).max())
    bounded = bound_estimate(sampler, x0, obs, ctx, EPS, step=0)
    assert bool((paired_magnitude(bounded) <= ctx.write_ceil * (1 + 1e-5)).all())
    # The clamp lowered coefficients, and the sampler says how many.
    assert 0.0 < float(sampler.last_clip_bind_fraction) <= 1.0
    quiet, obs2, ctx2, _ = _prepared(setting)
    bound_estimate(quiet, torch.zeros_like(target), obs2, ctx2, EPS, step=0)
    assert float(quiet.last_clip_bind_fraction) == 0.0
    assert quiet.reverse_stats["clip_bind_fraction"] == 0.0


def test_the_noise_estimate_has_one_owner(setting) -> None:
    proc, target, _, _ = setting
    model = P.Oracle(target, proc)
    cpu = torch.device("cpu")
    assert noise_estimator(P.sampler(model, "replace_freeze_dc"), cpu) is model.dc_layer
    del model.dc_layer
    # Samplers are built per sample() call; the default estimator is built once.
    first = noise_estimator(P.sampler(model, "replace_freeze_dc"), cpu)
    assert noise_estimator(P.sampler(model, "replace_freeze_dc"), cpu) is first


def test_a_declared_noise_sigma_sets_the_envelope_not_the_estimate(setting) -> None:
    """The envelope reads the sigma the DC layer reads (``noise_sigma_source``), not a second estimate."""
    _, target, meas, _ = setting
    sigma = torch.full((target.shape[0],), 0.37)
    sampler, _, ctx, _ = _prepared(
        setting, decay_envelope="per_sample", measurement_noise_sigma=sigma
    )
    assert envelope_noise(sampler, meas.device) is sigma
    torch.testing.assert_close(ctx.decay.sigma2, sigma.square())
    _, _, estimated, _ = _prepared(setting, decay_envelope="per_sample")
    assert not torch.allclose(estimated.decay.sigma2, sigma.square())



def test_the_envelope_bins_along_the_process_line_axis() -> None:
    """``per_sample`` fits the mask's lines: columns once the process removes columns (#2160)."""
    from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess

    proc = KSpaceUndersamplingProcess(
        num_timesteps=P.T,
        base_acceleration=1.0,
        max_acceleration=8.0,
        center_fraction=0.08,
        mask_type="density_nested",
        mask_direction="phase",
        phase_encode_axis=-1,
        enforce_nested=True,
        train_identity_rung=True,
        seed=42,
    )
    assert proc.line_axis == "x"
    target = P.kspace().transpose(-1, -2).contiguous()
    mask = P.mask(proc)
    meas = target * mask
    sampler = P.sampler(P.Oracle(target, proc), "replace_freeze_dc", decay_envelope="per_sample")
    obs = sampler._observed_support(meas, mask, EPS)
    ctx = prepare_reverse(sampler, meas, obs, eps=EPS)
    assert ctx.decay is not None and ctx.decay.axis.name == "column"


def test_spirit_calibrates_on_the_columns_of_a_column_mask() -> None:
    """The kernel is 3 lines by 5 readout samples, so on a column mask the projection is
    the one of the transposed plane; PLANTED: the untransposed one differs."""
    from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess
    from spectramr.models.diffusion.reverse_spirit import build_spirit

    proc = KSpaceUndersamplingProcess(
        num_timesteps=P.T,
        base_acceleration=1.0,
        max_acceleration=8.0,
        center_fraction=0.08,
        mask_type="density_nested",
        mask_direction="phase",
        phase_encode_axis=-1,
        enforce_nested=True,
        train_identity_rung=True,
        seed=42,
    )
    target = P.kspace().transpose(-1, -2).contiguous()
    mask = P.mask(proc)
    meas = target * mask
    sampler = P.sampler(P.Oracle(target, proc), "replace_freeze_dc", projection="spirit")
    obs = sampler._observed_support(meas, mask, EPS)
    ctx = prepare_reverse(sampler, meas, obs, eps=EPS)
    estimate = meas + (1 - obs) * target.flip(-1)
    out = ctx.projector(estimate.clone(), obs, where="test")
    on_columns = build_spirit(sampler, meas.mT, obs.mT)(estimate.mT, obs.mT, where="test").mT
    on_rows = build_spirit(sampler, meas, obs)(estimate, obs, where="test")
    assert torch.equal(out, on_columns) and not torch.allclose(out, on_rows, rtol=1e-3)
    assert torch.equal(out * obs, estimate * obs)


def test_a_row_mask_keeps_the_row_envelope(setting) -> None:
    _, _, ctx, _ = _prepared(setting, decay_envelope="per_sample")
    assert ctx.decay.axis.name == "row"


@pytest.mark.parametrize("mode", sorted(HOOKED_REVERSE_MODES))
def test_the_noise_order_changes_nothing_at_sigma_zero(setting, mode) -> None:
    """Every hooked loop, ``additive_normalized`` (band normalisation between refine and bound) included."""
    proc, target, meas, mask = setting
    runs = [
        P.sampler(P.Oracle(target, proc), mode, **kw).sample(meas, mask, start_timestep=P.HEAD)
        for kw in ({}, {"noise_order": "after_bound"})
    ]
    assert torch.equal(runs[0], runs[1])


@pytest.mark.parametrize("mode", sorted(HOOKED_REVERSE_MODES))
def test_the_default_noise_order_is_the_declared_before_bound(setting, mode) -> None:
    """The sigma > 0 arms that declare no order keep their exact seeded trajectory."""
    proc, target, meas, mask = setting
    runs = [
        P.sampler(
            P.Oracle(target, proc), mode, sampler_sigma=0.05, sampler_seed=3, **kw
        ).sample(meas, mask, start_timestep=P.HEAD)
        for kw in ({}, {"noise_order": "before_bound"})
    ]
    assert torch.equal(runs[0], runs[1])


@pytest.mark.parametrize(("order", "exceeds"), [("before_bound", False), ("after_bound", True)])
def test_only_after_bound_lets_the_noise_past_the_clamp(setting, order, exceeds) -> None:
    """PLANTED: noise far above the ceiling survives the clamp only when it is added after it."""
    _, target, meas, _ = setting
    sampler, obs, ctx, measured = _prepared(
        setting, sampler_sigma=100.0, sampler_seed=0, noise_order=order
    )
    x0 = refine_estimate(sampler, target, meas, obs, ctx, where="test")
    out = bound_estimate(sampler, x0, obs, ctx, EPS, step=0)
    over = paired_magnitude(out) > ctx.write_ceil * (1 + 1e-5)
    assert bool(over[~measured].any()) is exceeds
    assert not bool(over[measured].any())
    assert torch.equal(out * obs, meas * obs)


@pytest.mark.parametrize(
    ("mode", "options"),
    [
        ("additive_normalized", {}),
        ("replace_freeze_dc", {"decay_envelope": "per_sample_radial"}),
        ("replace_freeze_dc", {"projection": "spirit"}),
        ("replace_freeze_dc", {"projection": "joint_tv"}),
    ],
    ids=["band_energy", "radial_envelope", "spirit", "joint_tv"],
)
def test_never_acquired_lines_do_not_move_the_acquired_ones(mode, options) -> None:
    """What the network writes where the scanner measured nothing must not reach the rest."""
    proc = P.process(8.0)
    lines = torch.ones(2, P.H, dtype=torch.bool)
    lines[:, :8] = False
    lines[:, -8:] = False
    plane = lines[:, None, :, None].float()
    target = P.kspace() * plane
    t = torch.full((2,), P.HEAD)
    mask = proc.cascade_batch_masks(t, (P.H, P.W), torch.device("cpu"), acquired=lines).float()

    def run(junk: float) -> torch.Tensor:
        estimate = target + junk * target.abs().amax() * (1.0 - plane)
        sampler = P.sampler(P.Oracle(estimate, proc), mode, **options)
        out = sampler.sample(target * mask, mask, measured_lines=lines)
        assert isinstance(out, torch.Tensor)
        return out

    assert torch.equal(run(50.0), run(0.0))


def test_never_acquired_zeros_do_not_loosen_the_shell_bound() -> None:
    """Zeros counted in a shell's RMS let its acquirable bins exceed ``ratio * E``."""
    from spectramr.models.diffusion.reverse_decay_bound import (
        bound_bins_by_decay,
    )

    proc, ratio = P.process(8.0), 1.5
    lines = torch.ones(2, P.H, dtype=torch.bool)
    lines[:, :5] = False
    lines[:, -5:] = False
    plane = lines[:, None, :, None].float()
    target = P.kspace() * plane
    t = torch.full((2,), P.HEAD)
    obs = proc.cascade_batch_masks(t, (P.H, P.W), torch.device("cpu"), acquired=lines).float()
    sampler = P.sampler(P.Oracle(target, proc), "replace_freeze_dc", decay_envelope="per_sample_radial")
    sampler.measured_lines = lines
    ctx = prepare_reverse(sampler, target * obs, obs, eps=EPS)
    assert ctx.decay is not None
    loud = torch.full_like(target, float(target.abs().amax())) * plane
    out, _ = bound_bins_by_decay(
        loud, ctx.decay, obs, ratio=ratio, log_scaled=False, acquirable=ctx.acquirable
    )
    axis = ctx.decay.axis
    free = (1.0 - obs) * plane * (axis.coord_map() >= 1)
    power = out[:, :1].square() + out[:, 1:2].square()
    rms = (axis.reduce_sum(power * free) / axis.reduce_sum(free).clamp_min(1.0)).sqrt()
    assert bool((rms <= ratio * ctx.decay.bin_rms() * (1 + 1e-4)).all())
