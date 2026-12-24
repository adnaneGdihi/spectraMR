"""``ring_rung_normalized_l1``: acquired-only gradient, flat ring share, per-rung EMA rows."""

from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from spectramr.core.metrics.ring_power import RING_PARTITION, ring_partition
from spectramr.models.losses.complex_losses import ComplexL1Loss
from spectramr.models.losses.ring_rung_normalized_loss import RingRungNormalizedL1Loss

B, C, S, T = 2, 3, 32, 8


def _stacked(z: torch.Tensor) -> torch.Tensor:
    return torch.view_as_real(z).movedim(-1, 2).flatten(1, 2)


def _pair(seed: int = 0, scale: float = 0.3) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    target = torch.randn(B, C, S, S, dtype=torch.complex64, generator=g)
    pred = target + scale * torch.randn(B, C, S, S, dtype=torch.complex64, generator=g)
    return _stacked(pred), _stacked(target)


def _acquired(columns_missing: int = 5) -> torch.Tensor:
    plane = torch.ones(B, 1, S, S)
    plane[..., :columns_missing] = 0.0
    return plane


def _loss(**kw: float) -> RingRungNormalizedL1Loss:
    return RingRungNormalizedL1Loss(num_rungs=T, ema_decay=kw.get("ema_decay", 0.9))


def test_bins_the_scanner_never_wrote_get_exactly_zero_gradient() -> None:
    """Planted: a residual on the padded lines must not move the prediction there."""
    pred, target = _pair()
    pred = pred.clone().requires_grad_(True)
    acquired = _acquired()
    _loss()(pred, target, acquired=acquired, timesteps=torch.tensor([1, 4])).backward()
    grad = pred.grad
    assert grad is not None
    assert torch.equal(grad[..., :5], torch.zeros_like(grad[..., :5]))
    assert grad[..., 5:].abs().sum() > 0


def _ring_shares(loss_fn, pred: torch.Tensor, target: torch.Tensor, **kw) -> torch.Tensor:
    """Directional gradient share per ring: sum_b g_b r_b over the ring, normalised to 1.

    It is dL/d(alpha_j) for pred = target + alpha_j r restricted to ring j, the part of the
    loss each ring drives; the bin-summed |g| is not the share, it scales as 1/v.
    """
    pred = pred.clone().requires_grad_(True)
    loss_fn(pred, target, **kw).backward()
    directional = (pred.grad * (pred - target).detach()).sum(dim=(0, 1)).flatten()
    rings = torch.nn.functional.one_hot(ring_partition(S, S, torch.device("cpu")), 5).float()
    share = directional @ rings
    return share / share.sum()


def _power_law_pair(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    ky = torch.arange(S) - S // 2
    rho = torch.sqrt((ky[:, None] ** 2 + ky[None, :] ** 2).float()) / (S / 2)
    envelope = (rho + 0.03) ** -3
    noise = torch.randn(B, C, S, S, dtype=torch.complex64, generator=g)
    target = torch.randn(B, C, S, S, dtype=torch.complex64, generator=g)
    return _stacked(target + noise * envelope), _stacked(target)


def test_after_fifty_ema_steps_every_ring_drives_a_roughly_equal_share() -> None:
    loss_fn = _loss(ema_decay=0.9)
    acquired = torch.ones(B, 1, S, S)
    timesteps = torch.tensor([3, 3])
    for seed in range(50):
        pred, target = _power_law_pair(seed)
        loss_fn(pred, target, acquired=acquired, timesteps=timesteps)
    pred, target = _power_law_pair(99)
    flat = 1.0 / len(RING_PARTITION)
    normalised = _ring_shares(loss_fn, pred, target, acquired=acquired, timesteps=timesteps)
    assert normalised.max() < 1.5 * flat and normalised.min() > flat / 1.5, normalised
    raw = ComplexL1Loss(reduction="mean", restrict_to_acquired=True)
    plain = _ring_shares(raw, pred, target, acquired=acquired)
    assert plain.max() / plain.min() > 1.5**2, plain


def test_a_batch_at_one_rung_moves_only_that_row_and_a_first_seen_cell_reads_one() -> None:
    loss_fn = _loss()
    pred, target = _pair()
    value = loss_fn(pred, target, acquired=_acquired(), timesteps=torch.tensor([7, 7]))
    assert value.item() == pytest.approx(1.0, abs=1e-6)
    assert torch.equal(loss_fn.v[:7], torch.zeros(7, 5)) and (loss_fn.v[7] > 0).all()
    assert torch.equal(loss_fn.count[7], torch.ones(5))
    assert torch.equal(loss_fn.count[:7], torch.zeros(7, 5))


def test_no_grad_and_eval_leave_the_normaliser_untouched() -> None:
    loss_fn = _loss()
    pred, target = _pair()
    kw = {"acquired": _acquired(), "timesteps": torch.tensor([2, 5])}
    loss_fn(pred, target, **kw)
    v, count = loss_fn.v.clone(), loss_fn.count.clone()
    other, _ = _pair(seed=3, scale=2.0)
    with torch.no_grad():
        loss_fn(other, target, **kw)
    loss_fn.eval()
    loss_fn(other, target, **kw)
    assert torch.equal(loss_fn.v, v) and torch.equal(loss_fn.count, count)


def test_the_ema_blends_a_seen_cell_toward_the_new_mean() -> None:
    loss_fn = _loss(ema_decay=0.5)
    pred, target = _pair()
    kw = {"acquired": torch.ones(B, 1, S, S), "timesteps": torch.tensor([0, 0])}
    loss_fn(pred, target, **kw)
    first = loss_fn.v[0].clone()
    loss_fn(target + 2.0 * (pred - target), target, **kw)
    assert torch.allclose(loss_fn.v[0], 0.5 * first + 0.5 * (2.0 * first), rtol=1e-4)


@pytest.mark.parametrize(
    ("missing", "match"), [("acquired", "acquired plane"), ("timesteps", "integer rung indices")]
)
def test_a_missing_side_input_raises(missing: str, match: str) -> None:
    pred, target = _pair()
    kw = {"acquired": _acquired(), "timesteps": torch.tensor([0, 1])}
    kw.pop(missing)
    with pytest.raises(ValueError, match=match):
        _loss()(pred, target, **kw)


def test_a_timestep_past_the_ladder_fires_the_async_assert() -> None:
    pred, target = _pair()
    with pytest.raises(RuntimeError, match="outside"):
        _loss()(pred, target, acquired=_acquired(), timesteps=torch.tensor([0, T]))


def test_float_timesteps_and_mismatched_shapes_raise() -> None:
    pred, target = _pair()
    with pytest.raises(ValueError, match="integer rung indices"):
        _loss()(pred, target, acquired=_acquired(), timesteps=torch.tensor([0.0, 1.0]))
    with pytest.raises(ValueError, match="differ"):
        _loss()(pred[:, :4], target, acquired=_acquired(), timesteps=torch.tensor([0, 1]))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_rungs": 0, "ema_decay": 0.9},
        {"num_rungs": 3.0, "ema_decay": 0.9},
        {"num_rungs": 3, "ema_decay": 1.0},
        {"num_rungs": 3, "ema_decay": 0.0},
    ],
)
def test_illegal_knobs_raise_at_construction(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        RingRungNormalizedL1Loss(**kwargs)


def test_the_state_round_trips_and_refuses_another_ladder() -> None:
    loss_fn = _loss()
    pred, target = _pair()
    loss_fn(pred, target, acquired=_acquired(), timesteps=torch.tensor([1, 6]))
    fresh = _loss()
    fresh.load_loss_state_dict(loss_fn.loss_state_dict())
    assert torch.equal(fresh.v, loss_fn.v) and torch.equal(fresh.count, loss_fn.count)
    with pytest.raises(RuntimeError, match="num_rungs"):
        RingRungNormalizedL1Loss(num_rungs=T + 1, ema_decay=0.9).load_loss_state_dict(
            loss_fn.loss_state_dict()
        )


def test_the_diffusion_computer_delivers_acquired_and_timesteps(tmp_path) -> None:
    """Fires through ``UnifiedDiffusionLossComputer.compute``, as the diffusion step calls it."""
    from pathlib import Path

    import yaml

    from spectramr.config.settings import TrainingSettings
    from spectramr.models.losses.computers.unified_diffusion_reconstruction import (
        UnifiedDiffusionLossComputer,
    )

    arm = (
        Path(__file__).resolve().parents[4]
        / "experiments/inprogress/kspace_filling/experiment_11_kspace_cold_diffusion.yaml"
    )
    raw = yaml.safe_load(arm.read_text())
    entry = {"name": "ring_rung_normalized_l1", "weight": 1.0, "enabled": True}
    entry["kwargs"] = {"num_rungs": T, "ema_decay": 0.9}
    raw["losses"]["kspace_losses"].append(entry)
    (tmp_path / "arm.yaml").write_text(yaml.safe_dump(raw))
    settings = TrainingSettings.from_yaml(str(tmp_path / "arm.yaml"))
    computer = UnifiedDiffusionLossComputer(config=settings, device=torch.device("cpu"))
    loss_fn = _loss()
    pred, target = _pair()
    out = computer.compute(
        pred=pred,
        target=target,
        iteration=5000,
        timesteps=torch.tensor([4, 4]),
        losses_dict={"ring_rung_normalized_l1": loss_fn},
        mask=torch.ones(B, 1, S, S),
        acquired=_acquired(),
    )
    assert out.components["ring_rung_normalized_l1"].item() == pytest.approx(1.0, abs=1e-6)
    assert torch.equal(loss_fn.count[4], torch.ones(5))


def test_registered_from_a_cold_import_of_the_losses_package() -> None:
    code = (
        "import spectramr.models.losses as L;"
        "cls = L.LossRegistry.get_loss_class('ring_rung_normalized_l1');"
        "print(cls.__name__, cls.requires_linear_kspace)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "RingRungNormalizedL1Loss True"


def test_the_all_reduce_runs_once_per_training_step_and_never_in_validation(monkeypatch) -> None:
    """Planted second rank: a collective entered only by some ranks would hang the job."""
    import spectramr.models.losses.ring_rung_normalized_loss as mod

    calls: list[torch.Tensor] = []

    def _all_reduce(tensor: torch.Tensor, op=None) -> None:
        calls.append(tensor.clone())
        tensor.mul_(2.0)  # a second rank with the same batch

    monkeypatch.setattr(mod.dist, "is_available", lambda: True)
    monkeypatch.setattr(mod.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(mod.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(mod.dist, "all_reduce", _all_reduce)
    loss_fn = _loss()
    pred, target = _pair()
    kw = {"acquired": _acquired(), "timesteps": torch.tensor([2, 2])}
    loss_fn(pred, target, **kw)
    assert len(calls) == 1
    # Twice the sums over twice the counts: the EMA reads the reduced mean, the local one here.
    assert torch.allclose(loss_fn.v[2], calls[0][0, 2] / calls[0][1, 2])
    with torch.no_grad():
        loss_fn(pred, target, **kw)
    loss_fn.eval()
    loss_fn(pred, target, **kw)
    assert len(calls) == 1


def test_one_non_finite_bin_stays_in_its_cell_and_never_reaches_the_normaliser() -> None:
    """Planted: an inf in one acquired bin of sample 0 (rung 1); sample 1 sits at rung 2."""
    loss_fn = _loss()
    pred, target = _pair()
    kw = {"acquired": _acquired(), "timesteps": torch.tensor([1, 2])}
    loss_fn(pred, target, **kw)
    v_before, count_before = loss_fn.v.clone(), loss_fn.count.clone()
    bad = pred.clone()
    bad[0, 0, S // 2, S // 2] = float("inf")  # the centre ring of sample 0, an acquired column
    value = loss_fn(bad, target, **kw)
    assert not torch.isfinite(value)  # the step is still visibly bad
    assert torch.isfinite(loss_fn.v).all()
    assert torch.equal(loss_fn.v[1, 0], v_before[1, 0])
    assert torch.equal(loss_fn.count[1, 0], count_before[1, 0])
    assert torch.equal(loss_fn.count[2], count_before[2] + 1)  # the clean sample still updates
    assert torch.isfinite(loss_fn(pred, target, **kw))


def test_the_ring_partition_is_built_once_per_plane() -> None:
    loss_fn = _loss()
    pred, target = _pair()
    for _ in range(3):
        loss_fn(pred, target, acquired=_acquired(), timesteps=torch.tensor([0, 1]))
    assert list(loss_fn._ring_cache) == [(S, S, torch.device("cpu"))]


def _gloo_worker(rank: int, store: str, out: str) -> None:
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        loss_fn = _loss()
        for step in range(3):
            pred, target = _pair(seed=10 * step + rank)
            loss_fn(pred, target, acquired=_acquired(), timesteps=torch.tensor([1, 6]))
        torch.save({"v": loss_fn.v, "count": loss_fn.count}, f"{out}.{rank}")
    finally:
        dist.destroy_process_group()


def test_two_gloo_ranks_calling_every_step_keep_one_normaliser(tmp_path) -> None:
    """Every rank enters the collective on every training forward, so the replicas agree
    and equal the EMA of the pooled batch; a rank that skipped a step would hang the peer."""
    import torch.multiprocessing as mp

    out = str(tmp_path / "state")
    mp.spawn(_gloo_worker, args=(str(tmp_path / "store"), out), nprocs=2, join=True)
    ranks = [torch.load(f"{out}.{r}") for r in range(2)]
    assert torch.equal(ranks[0]["v"], ranks[1]["v"])
    assert torch.equal(ranks[0]["count"], ranks[1]["count"])

    pooled = _loss()
    for step in range(3):
        pairs = [_pair(seed=10 * step + r) for r in range(2)]
        pred = torch.cat([p for p, _ in pairs])
        target = torch.cat([t for _, t in pairs])
        acquired = torch.cat([_acquired(), _acquired()])
        pooled(pred, target, acquired=acquired, timesteps=torch.tensor([1, 6, 1, 6]))
    assert torch.allclose(ranks[0]["v"], pooled.v, rtol=1e-5, atol=1e-7)
