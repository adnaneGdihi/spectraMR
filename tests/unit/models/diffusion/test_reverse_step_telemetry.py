"""Per-step, per-ring reverse telemetry: envelope bind, clamp bind and commitment regret."""

from __future__ import annotations

import ast
import pathlib

import pytest
import torch

from spectramr.core.metrics.ring_power import RING_PARTITION, ring_partition
from spectramr.data.normalization.kspace_log import compress_kspace_log
from spectramr.models.diffusion import reverse_step_telemetry as T
from spectramr.models.diffusion.kspace_process import KSpaceUndersamplingProcess
from spectramr.models.diffusion.reverse_bound import bound_estimate
from spectramr.models.diffusion.reverse_decay_bound import (
    unmeasured_decay_bins,
)
from spectramr.models.diffusion.reverse_hooks import prepare_reverse
from tests.unit.models.diffusion import _reverse_phantom as P

pytestmark = pytest.mark.unit

EPS = 1e-8
ENV, ENV_N, CLIP, CLIP_N, REGRET, FROZEN = range(6)
RINGS = len(RING_PARTITION)


@pytest.fixture(scope="module")
def setting():
    proc = P.process(8.0)
    target = P.kspace()
    mask = P.mask(proc)
    return proc, target, target * mask, mask


def _t0_run(model, meas, mask, **kw) -> tuple[dict, dict]:
    sampler = P.sampler(model, "replace_freeze_dc_t0", **kw)
    sampler.sample(meas, mask, start_timestep=P.HEAD)
    stats = sampler.reverse_stats
    record = stats["step_telemetry"]
    assert record is not None and record["regret"] is True
    assert len(record["table"]) == stats["effective_steps"]
    return record, stats


def _regret(record: dict) -> list[float]:
    return [v for rows in record["table"].values() for v in rows[REGRET]]


def _base_two_process() -> KSpaceUndersamplingProcess:
    """``mask(0)`` is the R=2 rung, so the terminal call itself reveals the other half."""
    return KSpaceUndersamplingProcess(
        num_timesteps=P.T,
        base_acceleration=2.0,
        max_acceleration=8.0,
        center_fraction=0.08,
        mask_type="density_nested",
        mask_direction="phase",
        phase_encode_axis=-2,
        enforce_nested=True,
        seed=42,
    )


@pytest.mark.parametrize("ladder", ["identity_rung", "base_two"])
def test_a_restorer_that_never_changes_its_estimate_has_zero_regret(setting, ladder) -> None:
    """PLANTED: every frozen bin already holds the terminal estimate, so regret is exactly 0.

    On the ``base_two`` ladder the terminal call first writes half the plane; those
    bins were never frozen and must not count, or the constant restorer scores |x0|^2.
    """
    proc, target, meas, mask = setting
    if ladder == "base_two":
        proc = _base_two_process()
        mask = P.mask(proc)
        meas = target * mask
    record, _ = _t0_run(P.Oracle(target, proc), meas, mask)
    assert all(v == 0.0 for v in _regret(record))
    assert sum(sum(rows[FROZEN]) for rows in record["table"].values()) > 0


class _SwitchAt(torch.nn.Module):
    """Predicts ``2 * target`` above timestep ``switch`` and ``target`` from it down."""

    def __init__(self, target: torch.Tensor, proc: KSpaceUndersamplingProcess, switch: int):
        super().__init__()
        self.target, self.kspace_process, self.switch = target, proc, switch

    def forward(self, x: torch.Tensor, t: torch.Tensor, **_kw: object) -> torch.Tensor:
        return self.target * (2.0 if int(t[0]) > self.switch else 1.0)


def test_regret_lands_on_the_step_that_froze_the_bin(setting) -> None:
    """PLANTED: the estimate changes at a known step; only bins frozen before it carry regret."""
    proc, target, meas, mask = setting
    switch = 3
    record, stats = _t0_run(_SwitchAt(target, proc, switch), meas, mask)
    schedule = stats["schedule"]
    terminal = len(schedule) - 1
    froze = {i: sum(rows[FROZEN]) for i, rows in record["table"].items() if i < terminal}
    early = [i for i, n in froze.items() if n > 0 and schedule[i] > switch]
    late = [i for i, n in froze.items() if n > 0 and schedule[i] <= switch]
    assert len(early) >= 2 and late, f"the plant needs frozen bins on both sides: {froze}"
    for i in early:
        assert sum(record["table"][i][REGRET]) > 0, f"step {i} froze 2x the terminal estimate"
    for i in late:
        assert sum(record["table"][i][REGRET]) == 0.0, f"step {i} froze the terminal estimate"
    columns = T.step_columns(record)
    assert not [k for k in columns if k.startswith(f"val_rev_s{terminal:02d}_regret_")]


def test_a_restorer_whose_estimate_moves_between_steps_has_positive_regret(setting) -> None:
    """PLANTED: ``target * (1 + t/10) + x/2`` differs per step, so the t=0 overwrite has regret."""
    proc, target, meas, mask = setting
    record, _ = _t0_run(P.StepSensitive(target, proc), meas, mask)
    assert sum(_regret(record)) > 0
    # The terminal call freezes nothing before itself, so its own row is 0.
    last = record["table"][max(record["table"])]
    assert all(v == 0.0 for v in last[REGRET] + last[FROZEN])


@pytest.mark.parametrize("mode", ["replace_freeze_dc", "reveal_refine_dc", "support_ordered_dc"])
def test_modes_without_a_terminal_overwrite_publish_no_regret(setting, mode) -> None:
    proc, target, meas, mask = setting
    sampler = P.sampler(P.StepSensitive(target, proc), mode)
    sampler.sample(meas, mask, start_timestep=P.HEAD)
    record = sampler.reverse_stats["step_telemetry"]
    assert record["regret"] is False
    columns = " ".join(T.step_columns(record))
    assert "_regret_" not in columns and "_frozen_" not in columns
    assert "_clip_bind_" in columns


def test_a_loop_outside_the_hooks_publishes_no_record(setting) -> None:
    """``replace_freeze`` never reaches ``bound_estimate``: absent, not zeros."""
    proc, target, meas, mask = setting
    sampler = P.sampler(P.Oracle(target, proc), "replace_freeze")
    sampler.sample(meas, mask, start_timestep=P.HEAD)
    assert sampler.reverse_stats["step_telemetry"] is None


def _ring_share(rows: list[list[float]], row: int, ring: str) -> float:
    r = RING_PARTITION.index(ring)
    assert rows[row + 1][r] > 0, f"no {ring} coefficient was in scope"
    return rows[row][r] / rows[row + 1][r]


def _radial(setting):
    proc, _, meas, mask = setting
    sampler = P.sampler(
        P.Oracle(meas, proc), "replace_freeze_dc", decay_envelope="per_sample_radial"
    )
    obs = sampler._observed_support(meas, mask, EPS)
    ctx = prepare_reverse(sampler, meas, obs, eps=EPS)
    assert ctx.decay is not None and ctx.decay.axis.name == "radial"
    return sampler, meas, obs, ctx


def test_a_planted_double_overshoot_binds_the_whole_ring(setting) -> None:
    """PLANTED: every unmeasured shell of the ``high`` ring at 2x the envelope cap binds it fully.

    Radial shells round at half-integers and the ring edges sit at ``|k| = 16, 24``,
    so the plant runs one shell past each edge; ``mid1`` at 0.5x the cap stays 0.
    """
    sampler, meas, obs, ctx = _radial(setting)
    shells = ctx.decay.axis.bins
    factor = torch.where((shells >= 16) & (shells <= 24), 2.0, 0.5)
    cap = sampler.reverse_clip_ratio * ctx.decay.axis.spread(ctx.decay.bin_rms())
    magnitude = torch.where(torch.isfinite(cap), factor * cap, torch.zeros_like(cap))
    x0 = torch.zeros_like(meas)
    x0[:, 0::2] = magnitude.expand(-1, x0.shape[1] // 2, -1, -1)

    bound_estimate(sampler, x0, obs, ctx, EPS, step=4)
    record = sampler.step_recorder.publish()
    assert list(record["table"]) == [4], "the row is keyed by the schedule index it was given"
    rows = record["table"][4]
    assert _ring_share(rows, ENV, "high") == 1.0
    assert _ring_share(rows, ENV, "mid1") == 0.0
    assert 0.0 < T.envelope_bind_fraction(record) < 1.0


def test_the_envelope_scope_is_the_unmeasured_decay_bins(setting) -> None:
    """The denominator counts only what the divisor can touch, never the measured lines."""
    sampler, meas, obs, ctx = _radial(setting)
    bound_estimate(sampler, meas.clone(), obs, ctx, EPS, step=0)
    rows = sampler.step_recorder.publish()["table"][0]
    scope = unmeasured_decay_bins(obs, meas, ctx.decay.axis)[:, 0]
    ring = ring_partition(meas.shape[-2], meas.shape[-1], meas.device)
    expected = torch.bincount(ring, weights=scope.flatten(1).sum(0).float(), minlength=RINGS)
    assert rows[ENV_N] == expected.tolist()
    assert sum(rows[ENV_N]) < scope[0].numel() * scope.shape[0]


def test_the_clamp_bind_is_counted_per_ring(setting) -> None:
    """The ring counts add up to the scalar the sampler already published."""
    proc, target, meas, mask = setting
    sampler = P.sampler(P.Oracle(target, proc), "replace_freeze_dc")
    obs = sampler._observed_support(meas, mask, EPS)
    ctx = prepare_reverse(sampler, meas, obs, eps=EPS)
    bound_estimate(sampler, 100.0 * target, obs, ctx, EPS, step=0)
    rows = sampler.step_recorder.publish()["table"][0]
    total = sum(rows[CLIP]) / sum(rows[CLIP_N])
    assert total == pytest.approx(float(sampler.last_clip_bind_fraction), rel=1e-6)
    assert sum(rows[ENV_N]) == 0.0, "no envelope was fitted, so none is in scope"


def _two_step_recorder(log_scaled: bool, H: int = 8) -> T.StepRecorder:
    rec = T.StepRecorder(H, H, torch.device("cpu"), log_scaled=log_scaled)
    plane = torch.ones(1, 1, H, H, dtype=torch.bool)
    rec.clamp(plane, plane, step=0)
    rec.clamp(plane, plane, step=1)
    return rec


def _planes(H: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    a = torch.zeros(1, 2, H, H)
    a[:, 0] = 3.0
    b = torch.zeros(1, 2, H, H)
    b[:, 0] = 1.0
    return a, b


def test_regret_is_measured_in_linear_units() -> None:
    """Under log scaling the difference is taken after ``expm1``, not on the compressed values."""
    H = 8
    rec = _two_step_recorder(log_scaled=True, H=H)
    a, b = _planes(H)
    first = torch.zeros(1, 1, H, H, dtype=torch.int16)
    rec.regret(
        compress_kspace_log(a, channel_dim=-3),
        compress_kspace_log(b, channel_dim=-3),
        first,
        torch.ones(1, 1, H, H),
        step=1,
    )
    rows = rec.publish()["table"][0]
    counts = torch.bincount(ring_partition(H, H, torch.device("cpu")), minlength=RINGS)
    assert rows[REGRET] == pytest.approx([4.0 * float(c) for c in counts], rel=1e-5)
    assert rows[FROZEN] == [float(c) for c in counts]


def test_observed_bins_are_never_counted_as_frozen() -> None:
    """A bin the plan marks as written but that is observed carries no regret and no count."""
    H = 8
    rec = _two_step_recorder(log_scaled=False, H=H)
    a, b = _planes(H)
    unobserved = torch.zeros(1, 1, H, H)
    unobserved[..., : H // 2, :] = 1.0
    rec.regret(a, b, torch.zeros(1, 1, H, H, dtype=torch.int16), unobserved, step=1)
    rows = rec.publish()["table"][0]
    assert sum(rows[FROZEN]) == H * H / 2
    assert sum(rows[REGRET]) == pytest.approx(4.0 * H * H / 2)


def _rows(scale: float) -> list[list[float]]:
    return [[scale * (k + 1)] * RINGS for k in range(len(T.ROWS))]


def test_chunks_that_skip_different_steps_merge_by_schedule_index() -> None:
    held = {"table": {0: _rows(1.0), 2: _rows(1.0)}, "regret": True}
    new = {"table": {1: _rows(2.0), 2: _rows(2.0)}, "regret": True}
    merged = T.merge_step_records(held, new)
    assert list(merged["table"]) == [0, 1, 2]
    assert merged["table"][0] == _rows(1.0)
    assert merged["table"][1] == _rows(2.0)
    assert merged["table"][2] == _rows(3.0)
    assert T.merge_step_records(None, merged) is merged


def test_a_chunk_without_regret_withdraws_it_from_the_merge() -> None:
    """Regret summed over only some chunks is not the batch's regret."""
    held = {"table": {0: _rows(1.0)}, "regret": True}
    new = {"table": {0: _rows(1.0)}, "regret": False}
    assert T.merge_step_records(held, new)["regret"] is False
    assert T.merge_step_records(new, held)["regret"] is False


def test_the_recorder_holds_no_host_sync_but_the_publish() -> None:
    """The reverse loop must not stall on the host: one ``.tolist()`` in ``publish``, nothing else."""
    tree = ast.parse(pathlib.Path(T.__file__).read_text())
    syncs = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in {"item", "cpu", "numpy", "tolist"}:
            syncs.append(func.attr)
        if isinstance(func, ast.Name) and func.id in {"float", "int", "bool"}:
            syncs.append(func.id)
    assert syncs == ["tolist"]
    publish = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "publish"
    )
    assert "tolist" in ast.unparse(publish)
