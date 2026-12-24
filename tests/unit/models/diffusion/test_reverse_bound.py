"""Step 4 of the reverse hooks: an inflated estimate is clamped to the write ceiling."""

import dataclasses

import torch

from spectramr.models.diffusion.kspace_process import paired_magnitude
from spectramr.models.diffusion.reverse_bound import bound_estimate
from spectramr.models.diffusion.reverse_hooks import prepare_reverse
from tests.unit.models.diffusion import _reverse_phantom as P

EPS = 1e-8


def test_clamp_bounds_an_inflated_estimate_and_reports_binding() -> None:
    proc = P.process(8.0)
    target = P.kspace()
    meas = target * P.mask(proc)
    sampler = P.sampler(P.Oracle(target, proc), "replace_freeze_dc")
    obs = sampler._observed_support(meas, P.mask(proc), EPS)
    ctx = prepare_reverse(sampler, meas, obs, eps=EPS)
    plane = paired_magnitude(meas).shape
    ctx = dataclasses.replace(
        ctx, ceil=ctx.ceil.expand(plane).clone(), write_ceil=ctx.write_ceil.expand(plane).clone()
    )
    out = bound_estimate(sampler, 100.0 * target, obs, ctx, EPS, step=0)
    assert bool((paired_magnitude(out) <= ctx.write_ceil * (1 + 1e-5)).all())
    assert float(sampler.last_clip_bind_fraction) > 0.0
    assert torch.isfinite(out).all()
