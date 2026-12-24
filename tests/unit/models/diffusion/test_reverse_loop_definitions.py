"""Every reverse loop against a reference written from its definition.

The stand-in denoiser depends on its input, timestep and mask, so a loop that feeds a
wrong state, calls a wrong rung or reports a wrong support ends in a different output.
Data consistency is hard and the clip ratio is out of reach, which leaves the loop itself.
"""

from __future__ import annotations

import pytest
import torch

from tests.unit.models.diffusion import _reverse_phantom as P

RADIUS, ALPHA, BATCH = 3, 0.5, 2


class Net(torch.nn.Module):
    def __init__(self, proc) -> None:
        super().__init__()
        self.kspace_process = proc

    def forward(self, x, t, mask, **_kw):
        ramp = 0.01 * (t.view(-1, 1, 1, 1) + 1)
        return 0.6 * torch.roll(x, 3, -2) + 0.3 * torch.tanh(x.flip(-1)) + ramp + 0.05 * mask


class Reference:
    """The measurement ``y`` on ``obs``, the rung masks ``M(t)`` and ``D(x, t) = DC(net(x, t))``."""

    def __init__(self, net, obs_t: int, lines) -> None:
        self.net, self.lines = net, lines
        self.plane = torch.ones(BATCH, 1, P.H, P.W)
        if lines is not None:
            self.plane = self.plane * lines[:, None, :, None]
        self.obs = self.rung(obs_t)
        self.y = P.kspace() * self.obs

    def rung(self, t: int):
        level = torch.full((BATCH,), t)
        proc = self.net.kspace_process
        return proc.cascade_batch_masks(
            level, (P.H, P.W), torch.device("cpu"), acquired=self.lines
        ).float()

    def estimate(self, x, t: int, support):
        x0 = self.net(x, torch.full((BATCH,), t), support) * self.plane
        return x0 * (1 - self.obs) + self.y

    def grown(self, now: int, after: int):
        return (self.rung(after) - self.rung(now)).clamp(0) * (1 - self.obs)


def additive(r: Reference, schedule):
    x, known = r.y, r.obs
    for i, t in enumerate(schedule):
        x0 = r.estimate(x, t, known)
        if t == 0:
            return x0
        new = r.grown(t, schedule[i + 1] if i + 1 < len(schedule) else t - 1)
        x, known = x + x0 * new, (known + new).clamp(max=1)
    return x


def additive_normalized(r: Reference, schedule):
    x, known = r.y, r.obs
    total, count = torch.zeros_like(x), torch.zeros_like(r.obs)
    for i, t in enumerate(schedule):
        x0 = r.estimate(x, t, known)
        last = i + 1 == len(schedule)
        new = (1 - r.obs) * r.plane if last else r.grown(t, schedule[i + 1])
        total, count = total + x0 * new, count + new
        x = r.y + total / count.clamp(min=1)
        known = ((r.obs + count) > 0).float()
    return x


def reveal_once(r: Reference, schedule, *, rewrite_at_end=False, refine=False):
    x, known = r.y, r.obs
    for i, t in enumerate(schedule):
        last = i + 1 == len(schedule)
        new = ((r.plane if last else r.rung(schedule[i + 1])) - known).clamp(0)
        old = known - r.obs
        rewrite = rewrite_at_end and last
        if not (new.any() or rewrite or (refine and old.any())):
            continue
        x0 = r.estimate(x, t, known)
        if refine:
            x = torch.where(old > 0, (1 - ALPHA) * x + ALPHA * x0, x)
        x = x0 if rewrite else torch.where(new > 0, x0, x)
        known = (known + new).clamp(max=1)
    return x


def support_ordered(r: Reference, schedule):
    rows = [[j for j in range(P.H) if r.obs[b, 0, j].any()] for b in range(BATCH)]
    gaps = [[min(abs(h - j) for j in measured) for h in range(P.H)] for measured in rows]
    distance = torch.tensor(gaps)[:, None, :, None]
    x, frozen, n = r.y, torch.zeros_like(r.obs), len(schedule)
    for i, t in enumerate(schedule):
        visible = (r.rung(t) + r.obs).clamp(max=1)
        x = torch.where(frozen > 0, x, r.estimate(x * visible, t, visible))
        near = distance <= (P.H if i + 1 == n else 1 + (RADIUS - 1) * i // max(n - 2, 1))
        frozen = (frozen + (1 - r.obs) * near).clamp(max=1)
    return x


REFERENCES = {
    "additive": additive,
    "additive_normalized": additive_normalized,
    "replace_freeze": reveal_once,
    "replace_freeze_dc": reveal_once,
    "replace_freeze_dc_t0": lambda r, s: reveal_once(r, s, rewrite_at_end=True),
    "reveal_refine_dc": lambda r, s: reveal_once(r, s, refine=True),
    "single_call_dc": lambda r, s: r.estimate(r.y, s[0], r.obs),
    "support_ordered_dc": support_ordered,
}


def test_every_reverse_mode_has_a_reference() -> None:
    from spectramr.models.diffusion.kspace_process import VALID_REVERSE_MODES

    assert set(REFERENCES) == set(VALID_REVERSE_MODES)


@pytest.mark.parametrize("partial_fov", [False, True])
@pytest.mark.parametrize("obs_t", [P.HEAD, P.HEAD // 2], ids=["head_mask", "denser_mask"])
@pytest.mark.parametrize("mode", sorted(REFERENCES))
def test_the_loop_computes_its_definition(mode, obs_t, partial_fov) -> None:
    lines = None
    if partial_fov:
        lines = torch.ones(BATCH, P.H, dtype=torch.bool)
        lines[:, :6] = False
        lines[:, -4:] = False
    net = Net(P.process(8.0))
    reference = Reference(net, obs_t, lines)
    sampler = P.sampler(net, mode, reverse_clip_ratio=1e6)
    out, states = sampler.sample(
        reference.y,
        reference.obs,
        start_timestep=P.HEAD,
        measured_lines=lines,
        return_trajectory=True,
    )
    expected = REFERENCES[mode](reference, sampler.last_schedule)
    torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-5)
    assert torch.equal(states[-1], out)
