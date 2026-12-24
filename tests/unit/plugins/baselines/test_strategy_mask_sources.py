"""Where a baseline's validation and training masks come from, and what an arm must declare.

``cohort_ladder`` adapters get the strategy's rung masks; ``own_ladder`` adapters are asked
for theirs; an adapter that trains on cohort rungs gets one drawn per sample; a fully
sampled cohort declares ``support: full``; a metric only the cohort strategy can compute is
refused; and the arms' ladders are checked against the reference arm.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from spectramr_baselines.strategy import (
    UpstreamProcessStrategy,
)

from spectramr.config.schemas.training.scoring_ladder import ScoringLadderConfigSchema
from spectramr.core.cascade_levels import resolve_cascade_levels
from spectramr.core.metrics.computer import create_validation_metrics_computer
from spectramr.core.validation_fingerprint import FINGERPRINT_KEY, input_checksum
from spectramr.data.acquired_support import ACQUIRED_SUPPORT_KEY
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.utils.metric_views import MetricViews
from spectramr.models.diffusion.cold_rung import rung_mask
from tests.unit.plugins.baselines._cohort import (
    CDIFFMR_ARM,
    FDB_ARM,
    OFF_CENTRE,
    REFERENCE_ARM,
    SHEN_ARM,
    SIZE,
    Spy,
    baseline_input,
    batch_fields,
    ladder_config,
    make_strategy,
    multicoil,
    scoring_ladder,
    scoring_ladder_yaml,
    validate,
)


@pytest.mark.parametrize("arm", [FDB_ARM, SHEN_ARM], ids=["fdb", "shen2024"])
def test_the_arm_ladder_is_the_cohort_references(arm) -> None:
    """The copy cannot drift from the reference arm: it is checked, not trusted."""
    from spectramr.config.settings import TrainingSettings

    ref = TrainingSettings.from_yaml(str(REFERENCE_ARM))
    baseline = TrainingSettings.from_yaml(str(arm))
    ladder = baseline.training.scoring_ladder
    assert ladder.undersampling == ref.undersampling
    assert ladder.timesteps == ref.training.diffusion.timesteps
    assert ladder.support == "band"
    assert baseline.data.acquisition == ref.data.acquisition
    assert set(resolve_cascade_levels(baseline.validation)) <= set(
        resolve_cascade_levels(ref.validation)
    )


def test_the_own_ladder_arm_declares_no_cohort_ladder() -> None:
    from spectramr.config.settings import TrainingSettings

    arm = TrainingSettings.from_yaml(str(CDIFFMR_ARM))
    assert arm.training.scoring_ladder is None


class _OwnLadder(Spy):
    """An adapter scored on its own mask table: every other line, whatever the level."""

    VALIDATION_MASK_SOURCE = "own_ladder"

    def validation_mask(self, level, shape, device):
        mask = torch.zeros(1, 1, *shape[-2:], device=device)
        mask[..., :: int(level)] = 1
        return mask


def test_an_own_ladder_adapter_is_scored_on_its_own_masks(monkeypatch) -> None:
    spy = _OwnLadder()
    strategy = make_strategy(spy, monkeypatch, ladder=None)
    kspace = multicoil()
    validate(strategy, kspace)
    for row in strategy._last_cascade_rows:
        level = int(row["acceleration_level"])
        expected = spy.validation_mask(level, (SIZE, SIZE), torch.device("cpu"))
        assert torch.equal(spy.masks[level], expected.expand(2, 1, -1, -1))
        assert row["timestep"] is None
        assert row["acceleration_realized"] == pytest.approx(SIZE / len(range(0, SIZE, level)))
        image = strategy._ensure_image_domain_target(baseline_input(kspace))
        k = fft2c(torch.complex(image[:, :1], image[:, 1:]))
        mask = spy.masks[level]
        assert int(row[FINGERPRINT_KEY]) == int(input_checksum(k * mask, mask))


def test_an_own_ladder_adapter_refuses_a_declared_cohort_ladder(monkeypatch) -> None:
    with pytest.raises(ValueError, match="validates on its own mask ladder"):
        make_strategy(_OwnLadder(), monkeypatch)


class _TrainsOnRungs(Spy):
    def __init__(self, levels=(2, 8, 32)) -> None:
        super().__init__()
        self.levels = tuple(levels)
        self.train_masks: list[torch.Tensor] = []

    def training_accelerations(self):
        return self.levels

    def training_loss(self, x_0, batch=None, *, mask=None):
        self.train_masks.append(mask)
        return x_0.mean()


def _centre_run(lines: torch.Tensor) -> torch.Tensor:
    """The contiguous kept run through the centre line, as ``rank_lines`` defines the core."""
    n = lines.shape[-1]
    core = torch.zeros(n, dtype=torch.bool)
    i = n // 2
    while i >= 0 and lines[i]:
        core[i], i = True, i - 1
    i = n // 2 + 1
    while i < n and lines[i]:
        core[i], i = True, i + 1
    return core


def _draws(strategy, kspace, fields, n: int, seed: int) -> list[torch.Tensor]:
    adapter = strategy._adapter()
    adapter.train_masks.clear()
    target = baseline_input(kspace)
    torch.manual_seed(seed)
    for _ in range(n):
        strategy._compute_losses_impl(target, target, 0, batch_data=fields)
    return [m.clone() for m in adapter.train_masks]


def test_training_masks_are_fresh_cohort_draws_inside_the_support(monkeypatch) -> None:
    adapter = _TrainsOnRungs(levels=(8,))
    strategy = make_strategy(adapter, monkeypatch, bands=OFF_CENTRE)
    kspace = multicoil(bands=OFF_CENTRE)
    fields = batch_fields(kspace, OFF_CENTRE)
    ladder = strategy.scoring_ladder
    k = fft2c(torch.complex(*baseline_input(kspace).unbind(1)).unsqueeze(1))
    acquired = ladder.acquired(k, fields)
    t = torch.full((2,), int(ladder.rung(8).timestep))
    validation = ladder.masks(k, acquired, t)
    core = _centre_run(ladder.process.mask_at(ladder.timesteps - 1, (SIZE, SIZE))[0].bool())

    assert 0 < int(core.sum()) < SIZE
    draws = _draws(strategy, kspace, fields, 12, seed=0)
    assert torch.equal(ladder.masks(k, acquired, t), validation), "validation mask moved"
    for row in range(2):
        val_lines = validation[row, 0, 0].bool()
        seen = set()
        for mask in draws:
            plane = mask[row, 0]
            assert bool((plane == plane[:1]).all()), "not a line mask along the PE axis"
            lines = plane[0].bool()
            assert not bool((lines & ~acquired[row]).any()), "a line outside the support"
            assert int(lines.sum()) == int(val_lines.sum()), "the level's line count moved"
            assert bool((lines | ~core).all()), "the centre core was dropped"
            seen.add(tuple(lines.nonzero().flatten().tolist()))
        assert len(seen) > 1, "every draw is the same mask"
        assert seen != {tuple(val_lines.nonzero().flatten().tolist())}
    # Mask seeds are keyed on (mask seed, step, rank, sample), the step being the process's call
    # count (process_forward._dynamic_seeds), so a rerun starts from a fresh process.
    fresh = make_strategy(_TrainsOnRungs(levels=(8,)), monkeypatch, bands=OFF_CENTRE)
    again = _draws(fresh, kspace, fields, 12, seed=0)
    assert all(torch.equal(a, b) for a, b in zip(draws, again, strict=True)), "not reproducible"


def test_every_declared_training_level_is_drawn(monkeypatch) -> None:
    adapter = _TrainsOnRungs()
    strategy = make_strategy(adapter, monkeypatch)
    kspace = multicoil()
    fields = batch_fields(kspace)
    ladder = strategy.scoring_ladder
    k = fft2c(torch.complex(*baseline_input(kspace).unbind(1)).unsqueeze(1))
    acquired = ladder.acquired(k, fields)
    by_count = {
        (
            row,
            int(ladder.masks(k, acquired, torch.full((2,), int(r.timestep)))[row, 0, 0].sum()),
        ): lv
        for lv, r in zip(ladder.levels, ladder.rungs, strict=True)
        for row in range(2)
    }
    draws = _draws(strategy, kspace, fields, 12, seed=0)
    seen = {by_count[(row, int(m[row, 0, 0].sum()))] for m in draws for row in range(2)}
    assert seen == {2, 8, 32}


def test_the_first_training_batch_is_checked_per_contrast(monkeypatch) -> None:
    """The training queue keeps ``contrast`` beside the support image, so it is keyed by name."""
    kspace = multicoil()
    fields = batch_fields(kspace)
    adapter = _TrainsOnRungs()
    _draws(make_strategy(adapter, monkeypatch), kspace, fields, 1, seed=0)
    assert adapter.train_masks[0].shape == (2, 1, SIZE, SIZE)
    wrong = make_strategy(
        _TrainsOnRungs(), monkeypatch, bands={"T1": (30, 226), "FLAIR": (27, 226)}
    )
    with pytest.raises(ValueError, match=r"T1: declared 196, measured 195"):
        _draws(wrong, kspace, fields, 1, seed=0)


def test_a_training_batch_without_contrast_names_raises(monkeypatch) -> None:
    kspace = multicoil()
    unnamed = {ACQUIRED_SUPPORT_KEY: batch_fields(kspace)[ACQUIRED_SUPPORT_KEY]}
    with pytest.raises(ValueError, match="carries no 'contrast' names"):
        _draws(make_strategy(_TrainsOnRungs(), monkeypatch), kspace, unnamed, 1, seed=0)


def test_a_ladder_without_dynamic_masks_cannot_train(monkeypatch) -> None:
    raw = scoring_ladder_yaml()
    raw["undersampling"] = {**raw["undersampling"], "enable_dynamic_mask": False}
    ladder = ScoringLadderConfigSchema.model_validate(raw)
    with pytest.raises(ValueError, match="enable_dynamic_mask: false"):
        make_strategy(_TrainsOnRungs(), monkeypatch, ladder=ladder)


def test_an_own_ladder_adapter_cannot_train_on_cohort_rungs(monkeypatch) -> None:
    class _Both(_OwnLadder):
        def training_accelerations(self):
            return (2,)

    with pytest.raises(ValueError, match="the two must agree"):
        make_strategy(_Both(), monkeypatch, ladder=None)


def test_a_declared_full_support_keeps_every_line_and_needs_no_count(monkeypatch) -> None:
    """fastMRI is fully sampled: ``support: full`` is the cohort's full-support cascade."""
    spy = Spy()
    strategy = UpstreamProcessStrategy.__new__(UpstreamProcessStrategy)
    strategy.config = ladder_config(acquired_pe_lines="measured", ladder=scoring_ladder("full"))
    strategy.env = SimpleNamespace(generator=spy)
    strategy.device = torch.device("cpu")
    strategy._ensure_image_domain_target = lambda x: x
    strategy._metric_transform_views = lambda pred, target, cfg: MetricViews(pred, target)
    computer = create_validation_metrics_computer(["mae"])
    monkeypatch.setattr(
        type(strategy), "validation_metrics_computer", property(lambda self: computer)
    )
    strategy._bind_scoring_ladder()
    image = torch.randn(1, 2, SIZE, SIZE)
    strategy.validation_step(image, image, batch_idx=0)
    ladder = strategy.scoring_ladder
    k = fft2c(torch.complex(image[:, :1], image[:, 1:]))
    for level, rung in zip(ladder.levels, ladder.rungs, strict=True):
        full = rung_mask(ladder.process, torch.full((1,), int(rung.timestep)), k, None)
        assert torch.equal(spy.masks[level], full[:, :1])


def test_a_cohort_only_metric_is_refused_at_setup(monkeypatch) -> None:
    metrics = SimpleNamespace(compute=["mae", "ring_power_ratio_high"])
    with pytest.raises(ValueError, match=r"\['ring_power_ratio_high'\]"):
        make_strategy(Spy(), monkeypatch, metrics=metrics)
