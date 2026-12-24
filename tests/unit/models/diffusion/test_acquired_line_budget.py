"""R counts acquired phase-encode lines only (#2160), on non-square planes.

The supports below are M4Raw-like: a contiguous run of acquired columns with
never-acquired edges, 195/256 (T1/T2) and 198/256 (FLAIR) scaled onto the plane.
"""

from __future__ import annotations

from itertools import pairwise

import pytest
import torch

from spectramr.infrastructure.physics.sampling.native_spec import masks
from spectramr.models.diffusion.acquired_line_budget import LineRanking, check_declared_lines
from spectramr.models.diffusion.kspace_process import (
    KSpaceUndersamplingProcess,
    resolve_undersampling_kwargs,
)

LADDER = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0]

acquired_budget = masks.acquired_budget
core_budget_defect = masks.core_budget_defect


def dynamic_lines(draws, acquired, core, seeds, budget):
    """``masks.dynamic_lines`` with the per-seed ``randperm`` the caller owns."""
    n = draws.shape[-1]
    shuffle = torch.stack(
        [torch.randperm(n, generator=torch.Generator().manual_seed(int(s))) for s in seeds]
    )
    return masks.dynamic_lines(draws, acquired, core, shuffle, budget)


def budget_lines(ranking, timesteps, acquired):
    return masks.budget_lines(ranking.native, timesteps, acquired, strict=ranking.strict)


def rank_bins(cascade, *, strict, core=None):
    return LineRanking(*masks.rank_bins(cascade, strict=strict, core=core), strict)


def _process(axis: int, family: str = "density_nested", **over: object):
    arm = {
        "acceleration_type": family,
        "base_acceleration": 1.0,
        "max_acceleration": 32.0,
        "center_fraction": 0.08,
        "min_center_fraction": 0.02,
        "acceleration_range": LADDER,
        "mask_direction": "phase",
        "schedule_type": "step",
        "mask_seed": 42,
        "enforce_nested": family == "density_nested",
        **over,
    }
    kwargs = resolve_undersampling_kwargs(arm, phase_encode_axis=axis)
    return KSpaceUndersamplingProcess(num_timesteps=len(LADDER), **kwargs)


def _support(n: int, acquired: int, batch: int = 2) -> torch.Tensor:
    """Contiguous acquired lines with never-acquired edges, M4Raw's partial phase FOV."""
    lo = (n - acquired) // 2 - 2
    s = torch.zeros(batch, n, dtype=torch.bool)
    s[:, lo : lo + acquired] = True
    return s


def _lines(process, masks: torch.Tensor) -> torch.Tensor:
    across = -2 if process.line_dim == -1 else -1
    return (masks[:, 0] > 0).any(dim=across)


@pytest.mark.parametrize(("h", "w"), [(48, 80), (40, 64)])
@pytest.mark.parametrize("axis", [-1, -2])
@pytest.mark.parametrize(
    "family",
    ["density_nested", "equispaced", "random", "variable_density", "variable_density_2d_gaussian"],
)
def test_a_full_support_reproduces_the_cascade_bit_for_bit(h, w, axis, family) -> None:
    """Keeps every pinned mask and ladder test valid; the ladder gate builds without data."""
    process = _process(axis, family)
    full = process.acquired_support(torch.ones(2, 1, h, w))
    ranking = process._line_ranking((h, w))
    if int(ranking.kept[-1]) <= process._budget_core(ranking, (h, w))[1]:
        # A top rung that keeps the core alone is refused at any support (#1069).
        with pytest.raises(ValueError, match="ACS core"):
            process.cascade_batch_masks(torch.zeros(2, dtype=torch.long), (h, w), "cpu", acquired=full)
        return
    for t in range(len(LADDER)):
        steps = torch.full((2,), t, dtype=torch.long)
        before = process.cascade_batch_masks(steps, (h, w), torch.device("cpu"))
        after = process.cascade_batch_masks(steps, (h, w), torch.device("cpu"), acquired=full)
        assert torch.equal(before, after)


@pytest.mark.parametrize(("h", "w"), [(48, 80), (40, 64)])
def test_partial_support_counts_r_over_acquired_lines_and_stays_nested(h, w) -> None:
    process = _process(-1)
    support = _support(w, round(w * 195 / 256))
    previous = None
    for t, declared in enumerate(LADDER):
        steps = torch.full((2,), t, dtype=torch.long)
        lines = _lines(process, process.cascade_batch_masks(steps, (h, w), "cpu", support))
        assert not bool((lines & ~support).any()), "a never-acquired line was selected"
        assert bool(lines[:, process._line_ranking((h, w)).core].all()), "ACS core lost"
        realised = support.sum(-1).float() / lines.sum(-1).float()
        ranking = process._line_ranking((h, w))
        budget = acquired_budget(ranking.kept, support.sum(-1), w, strict=True)[0, t]
        assert int(lines[0].sum()) == int(budget)
        assert torch.allclose(realised, torch.full_like(realised, declared), rtol=0.35)
        if previous is not None:
            assert not bool((lines & ~previous).any()), f"t={t} re-adds a line"
        previous = lines


def test_a_mask_that_selects_a_never_acquired_line_is_caught() -> None:
    """PLANTED: the pre-#2160 mask ranks all lines, so it spends budget on empty ones."""
    process = _process(-1)
    support = _support(80, 61)
    steps = torch.full((2,), 1, dtype=torch.long)
    old = _lines(process, process.cascade_batch_masks(steps, (48, 80), "cpu"))
    new = _lines(process, process.cascade_batch_masks(steps, (48, 80), "cpu", support))
    assert bool((old & ~support).any())
    assert not bool((new & ~support).any())


def test_an_acs_core_wider_than_the_top_budget_raises() -> None:
    """PLANTED: a 10-line core against a 32x budget of round(80 * 40/80 / 32) = 1 line."""
    process = _process(-1, min_center_fraction=0.125, center_fraction=0.125)
    steps = torch.full((2,), len(LADDER) - 1, dtype=torch.long)
    with pytest.raises(ValueError, match="min_center_fraction"):
        process.cascade_batch_masks(steps, (48, 80), "cpu", _support(80, 40))


def test_q_sample_reads_the_support_off_the_data() -> None:
    process = _process(-1)
    x = torch.randn(2, 4, 48, 80)
    support = _support(80, 61)
    x = x * support[:, None, None, :]
    process.eval()
    _, masks = process.q_sample(x, torch.tensor([4, 4]))
    lines = _lines(process, masks)
    assert not bool((lines & ~support).any())
    kept = process._line_ranking((48, 80)).kept
    assert int(lines[0].sum()) == int(acquired_budget(kept, torch.tensor([61]), 80, strict=True)[0, 4])


def test_dynamic_draws_rank_only_acquired_lines() -> None:
    n = 80
    support = _support(n, 61)[0]
    core = torch.zeros(n, dtype=torch.bool)
    core[38:42] = True
    draw = core.clone()
    draw[[3, 10, 50, 70, 79]] = True
    budget = torch.tensor([round(int(draw.sum()) * 61 / n)])
    lines = dynamic_lines(draw[None], support[None], core, [7], budget)[0]
    assert not bool((lines & ~support).any())
    assert bool(lines[core].all())
    assert int(lines.sum()) == int(budget)
    full = torch.ones(1, n, dtype=torch.bool)
    assert torch.equal(dynamic_lines(draw[None], full, core, [7], draw.sum()[None])[0], draw)


def test_batched_dynamic_lines_equal_their_rows() -> None:
    """Each row of a batched call is the same row computed alone, with its own seed."""
    n = 80
    core = torch.zeros(n, dtype=torch.bool)
    core[38:42] = True
    draws = torch.rand(3, n, generator=torch.Generator().manual_seed(0)) < 0.3
    draws |= core
    acquired = torch.stack([_support(n, 61)[0], torch.ones(n, dtype=torch.bool), _support(n, 70)[0]])
    seeds = [5, 11, 2**31 - 2]
    budget = torch.tensor([9, 20, 12])
    batched = dynamic_lines(draws, acquired, core, seeds, budget)
    rows = [
        dynamic_lines(draws[i : i + 1], acquired[i : i + 1], core, seeds[i : i + 1], budget[i : i + 1])
        for i in range(3)
    ]
    assert torch.equal(batched, torch.cat(rows))


def test_dynamic_training_masks_respect_the_support() -> None:
    process = _process(-1, enable_dynamic_mask=True)
    x = torch.randn(2, 4, 48, 80) * _support(80, 61)[:, None, None, :]
    process.train(True)
    _, masks = process.q_sample(x, torch.tensor([3, 3]))
    assert not bool((_lines(process, masks) & ~_support(80, 61)).any())


@pytest.mark.parametrize("global_seed", [0, 1, 12345])
def test_a_dynamic_training_draw_does_not_move_the_validation_cascade(global_seed) -> None:
    """The fixed cascade is the same whether or not a dynamic draw ran first (any RNG state)."""
    support = _support(80, 61)
    steps = torch.tensor([2, 4])
    expected = _process(-1, enable_dynamic_mask=True).cascade_batch_masks(
        steps, (48, 80), torch.device("cpu"), acquired=support
    )
    process = _process(-1, enable_dynamic_mask=True)
    process.train(True)
    torch.manual_seed(global_seed)
    process.q_sample(torch.randn(2, 4, 48, 80) * support[:, None, None, :], steps)
    after = process.cascade_batch_masks(steps, (48, 80), torch.device("cpu"), acquired=support)
    assert torch.equal(after, expected)


class TestDeclaredCounts:
    def test_a_matching_per_contrast_mapping_passes(self) -> None:
        acquired = torch.cat([_support(256, 195, 1), _support(256, 198, 1)])
        out = check_declared_lines({"T1": 195, "FLAIR": 198}, acquired, ["T1", "FLAIR"])
        assert out["measured"] == [195, 198]

    def test_a_disagreeing_count_raises(self) -> None:
        """PLANTED: a manifest whose files acquire a different count than declared."""
        acquired = _support(256, 195, 2)
        with pytest.raises(ValueError, match="FLAIR: declared 198, measured 195"):
            check_declared_lines({"FLAIR": 198, "T1": 195}, acquired, ["FLAIR", "T1"])
        with pytest.raises(ValueError, match="declared 198"):
            check_declared_lines(198, acquired, None)

    def test_rows_flattened_from_depth_take_their_subject_contrast(self) -> None:
        acquired = torch.cat([_support(256, 195, 3), _support(256, 198, 3)])
        check_declared_lines({"T1": 195, "FLAIR": 198}, acquired, ["T1", "FLAIR"])

    @pytest.mark.parametrize("contrasts", [None, ["GRE", "T1"]])
    def test_a_mapping_without_a_name_for_every_row_raises(self, contrasts) -> None:
        with pytest.raises(ValueError, match="contrast"):
            check_declared_lines({"T1": 195}, _support(256, 195, 2), contrasts)

    def test_measured_records_without_checking(self) -> None:
        acquired = torch.cat([_support(320, 224, 1), _support(320, 192, 1)])
        assert check_declared_lines("measured", acquired, None)["measured"] == [192, 224]


def test_the_ranking_alone_reproduces_a_nested_cascade() -> None:
    """The mechanism, not the full-support shortcut: top ``kept_t`` by rank == the cascade."""
    process = _process(-1)
    ranking = process._line_ranking((48, 80))
    full = torch.ones(1, 80, dtype=torch.bool)
    for t in range(len(LADDER)):
        expected = process.mask_at(t, (48, 80)).any(dim=0)
        assert torch.equal(budget_lines(ranking, torch.tensor([t]), full)[0], expected)


@pytest.mark.parametrize("mode", ["replace_freeze_dc", "additive_normalized", "support_ordered_dc"])
def test_every_reverse_rung_is_built_over_the_measured_lines(mode) -> None:
    """The reverse loop's rungs must come from the support the measurement was built on."""
    from tests.unit.models.diffusion import _reverse_phantom as P

    process = _process(-1, family="density_nested")
    target = P.kspace()
    support = _support(P.W, 50)
    seen: list[object] = []
    original = process.cascade_batch_masks

    def spy(*args, **kwargs):
        seen.append(kwargs.get("acquired"))
        return original(*args, **kwargs)

    process.cascade_batch_masks = spy
    head = torch.full((2,), len(LADDER) - 1, dtype=torch.long)
    mask = original(head, (P.H, P.W), "cpu", acquired=support)
    sampler = P.sampler(
        P.Oracle(target, process), mode, num_timesteps=len(LADDER), sampling_steps=len(LADDER)
    )
    sampler.sample(target * mask, mask, measured_lines=support)
    assert seen and all(a is support for a in seen)


def test_the_registered_cold_mri_wrapper_carries_the_measured_lines() -> None:
    """The sampler validation actually gets (``get_sampler("cold_mri")``) must accept the lines.

    The sibling test above builds the core class directly, which is how the wrapper's missing
    parameter stayed invisible: the generator refuses a sampler that does not name
    ``measured_lines``, so every line-structured arm crashed its first validation.
    """
    from spectramr.models.diffusion.samplers import get_sampler
    from tests.unit.models.diffusion import _reverse_phantom as P

    process = _process(-1, family="density_nested")
    target = P.kspace()
    support = _support(P.W, 50)
    seen: list[object] = []
    original = process.cascade_batch_masks

    def spy(*args, **kwargs):
        seen.append(kwargs.get("acquired"))
        return original(*args, **kwargs)

    process.cascade_batch_masks = spy
    head = torch.full((2,), len(LADDER) - 1, dtype=torch.long)
    mask = original(head, (P.H, P.W), "cpu", acquired=support)
    model = P.Oracle(target, process)
    sampler = get_sampler(
        "cold_mri",
        model=model,
        num_timesteps=len(LADDER),
        max_acceleration=process.max_accel,
        center_fraction=0.08,
        sampling_steps=len(LADDER),
        reverse_mode="replace_freeze_dc",
        kspace_log_scaled=False,
    )
    sampler.sample(target * mask, mask, measured_lines=support)
    assert seen and all(a is support for a in seen)


@pytest.mark.parametrize("mode", ["replace_freeze_dc", "support_ordered_dc"])
def test_the_terminal_step_leaves_never_acquired_lines_zero(mode) -> None:
    """The model writes content on the padded lines; the reconstruction must not keep it.

    Those lines are exact zeros in the target, so a written value there is scored as
    error by every whole-plane metric. The integrity check (on) must also count them
    as owned by the measurement rather than as never written.
    """
    from tests.unit.models.diffusion import _reverse_phantom as P

    process = _process(-1, family="density_nested")
    hallucinating = P.kspace()  # content on every column, the padded ones included
    support = _support(P.W, 50)
    plane = support[:, None, None, :].float()
    head = torch.full((2,), len(LADDER) - 1, dtype=torch.long)
    mask = process.cascade_batch_masks(head, (P.H, P.W), "cpu", acquired=support)
    sampler = P.sampler(
        P.Oracle(hallucinating, process),
        mode,
        num_timesteps=len(LADDER),
        sampling_steps=len(LADDER),
        integrity_check="raise",
    )
    out = sampler.sample(hallucinating * plane * mask, mask, measured_lines=support)
    assert torch.equal(out * (1 - plane), torch.zeros_like(out))
    assert bool((out * plane).abs().sum() > 0)


def test_planted_without_measured_lines_the_terminal_step_fills_the_padding() -> None:
    from tests.unit.models.diffusion import _reverse_phantom as P

    process = _process(-1, family="density_nested")
    hallucinating = P.kspace()
    support = _support(P.W, 50)
    plane = support[:, None, None, :].float()
    head = torch.full((2,), len(LADDER) - 1, dtype=torch.long)
    mask = process.cascade_batch_masks(head, (P.H, P.W), "cpu", acquired=support)
    sampler = P.sampler(
        P.Oracle(hallucinating, process),
        "replace_freeze_dc",
        num_timesteps=len(LADDER),
        sampling_steps=len(LADDER),
    )
    out = sampler.sample(hallucinating * plane * mask, mask)
    assert bool((out * (1 - plane)).abs().sum() > 0)


def _centred_support(n: int, acquired: int) -> torch.Tensor:
    s = torch.zeros(1, n, dtype=torch.bool)
    lo = (n - acquired) // 2
    s[:, lo : lo + acquired] = True
    return s


def test_a_sparser_batch_after_a_dense_one_is_still_checked() -> None:
    """PLANTED (#2160 review): a 195-line batch passed, then a 144-line batch's top budget
    round(8 * 144 / 256) = 4 cuts the 5-line guaranteed core; a per-shape cache missed it."""
    process = _process(-1)
    top = torch.full((1,), len(LADDER) - 1, dtype=torch.long)
    process.cascade_batch_masks(top, (48, 256), "cpu", _centred_support(256, 195))
    with pytest.raises(ValueError, match="5-line ACS core"):
        process.cascade_batch_masks(top, (48, 256), "cpu", _centred_support(256, 144))


def test_the_budget_core_is_the_accelerators_guaranteed_core() -> None:
    process = _process(-1)
    ranking = process._line_ranking((48, 256))
    inner = process.mask_generator._get_accelerator(process.mask_type).accelerator
    core, n_core, top = process._budget_core(ranking, (48, 256))
    assert torch.equal(core, inner.guaranteed_core_lines(48, 256, torch.device("cpu")))
    assert (n_core, top) == (5, 8)


@pytest.mark.parametrize(("least", "refused"), [(195, False), (176, False), (175, True)])
def test_the_declared_sparsest_scan_is_refused_before_the_first_step(least, refused) -> None:
    """The top rung keeps a line beyond the 5-line core: round(8 * 176 / 256) = 6."""
    process = _process(-1)
    if refused:
        with pytest.raises(ValueError, match=r"round\(8 \* 175 / 256\) = 5"):
            process.check_core_budget(least, (48, 256))
    else:
        process.check_core_budget(least, (48, 256))


def test_core_budget_defect_rounds_like_the_budget() -> None:
    assert core_budget_defect(5, torch.tensor([8]), 256, 176, strict=True) is None
    assert "= 5 cannot hold the 5-line" in core_budget_defect(5, torch.tensor([8]), 256, 175, strict=True)


def test_a_sparser_dynamic_training_batch_after_a_dense_one_is_still_checked() -> None:
    """The production training path: q_sample in train mode with per-sample dynamic draws."""
    process = _process(-1, enable_dynamic_mask=True).train()
    top = torch.full((1,), len(LADDER) - 1, dtype=torch.long)

    def batch(acquired: int) -> torch.Tensor:
        return torch.randn(1, 2, 48, 256) * _centred_support(256, acquired)[:, None, None, :]

    process.q_sample(batch(195), top)
    with pytest.raises(ValueError, match="5-line ACS core"):
        process.q_sample(batch(144), top)


# ---------------------------------------------------------------------------
# P6: a strictly decreasing budget, computed top-down (owner decision 2026-11-22)
# ---------------------------------------------------------------------------

#: The cohort's 35-rung ladder (experiment_11_kspace_cold_diffusion.yaml).
COHORT_LADDER = [
    1.0, 1.103, 1.219, 1.347, 1.488, 1.641, 1.803, 2.0, 2.226, 2.485, 2.753, 3.048,
    3.413, 3.765, 4.197, 4.655, 5.224, 5.818, 6.4, 7.111, 8.0, 8.828, 9.846, 10.667,
    11.636, 12.8, 14.222, 16.0, 18.286, 19.692, 21.333, 23.273, 25.6, 28.444, 32.0,
]


def _cohort_process(family: str = "density_nested", **over: object):
    arm = {
        "acceleration_type": family,
        "density_power": 1.6,
        "base_acceleration": 1.0,
        "max_acceleration": 32.0,
        "center_fraction": 0.08,
        "min_center_fraction": 0.02,
        "acceleration_range": COHORT_LADDER,
        "mask_direction": "phase",
        "schedule_type": "step",
        "mask_seed": 42,
        "enforce_nested": family == "density_nested",
        **over,
    }
    kwargs = resolve_undersampling_kwargs(arm, phase_encode_axis=-1)
    return KSpaceUndersamplingProcess(num_timesteps=len(COHORT_LADDER), **kwargs)


@pytest.mark.parametrize("acquired", [195, 198])
def test_the_cohort_budget_is_strictly_decreasing_with_the_owner_table(acquired) -> None:
    """Top nine rungs keep 14..6 lines; the 32x rung keeps 6, one above the 5-line core."""
    process = _cohort_process()
    support = _centred_support(256, acquired)
    counts = []
    for t in range(len(COHORT_LADDER)):
        masks = process.cascade_batch_masks(torch.tensor([t]), (8, 256), "cpu", support)
        counts.append(int(_lines(process, masks)[0].sum()))
    assert counts[0] == acquired
    assert all(a > b for a, b in pairwise(counts)), counts
    assert counts[-9:] == [14, 13, 12, 11, 10, 9, 8, 7, 6]
    assert process._budget_core(process._line_ranking((8, 256)), (8, 256))[1] == 5


def test_planted_todays_rounding_duplicates_the_top_rungs() -> None:
    """The mutation the lift removes: plain rounding keeps 23.27x and 25.6x at 8 lines."""
    kept = _cohort_process()._line_ranking((8, 256)).kept
    plain = acquired_budget(kept, torch.tensor([195, 198]), 256, strict=False)
    assert plain[0, 31] == plain[0, 32] == 8
    assert plain[1, 30] == plain[1, 31] == 9
    lifted = acquired_budget(kept, torch.tensor([195, 198]), 256, strict=True)
    assert bool((lifted[:, :-1] > lifted[:, 1:]).all())


def test_a_continuous_schedule_keeps_the_plain_rounding() -> None:
    """Timesteps sharing a full-support count by pigeonhole share a budget too."""
    kept = torch.tensor([256, 200, 200, 120, 120, 8])
    table = acquired_budget(kept, torch.tensor([195]), 256, strict=True)[0]
    assert table[1] == table[2] and table[3] == table[4]
    assert torch.equal(acquired_budget(kept, torch.tensor([256]), 256, strict=True)[0], kept)


def test_a_ladder_that_cannot_stay_strictly_decreasing_is_refused() -> None:
    """PLANTED: 35 distinct rungs cannot keep distinct counts within 30 acquired lines."""
    kept = torch.arange(240, 30, -6)
    assert kept.numel() == 35
    defect = core_budget_defect(1, kept, 256, 30, strict=True)
    assert defect is not None and "strictly decreasing" in defect
    assert core_budget_defect(1, kept, 256, 30, strict=False) is None


@pytest.mark.parametrize("family", ["random", "variable_density", "variable_density_2d_gaussian"])
def test_a_2d_family_counts_r_over_its_acquired_bins(family) -> None:
    """Nested, inside the support, strictly decreasing, and R within tolerance over the support."""
    process = _process(-1, family, enforce_nested=True)
    h, w = 64, 64
    plane = torch.zeros(2, 1, h, w)
    plane[..., 8:57] = 1.0  # 49 of 64 lines, M4Raw's share
    support = process.acquired_support(plane)
    assert support.shape == (2, h * w) and process.budgets_bins
    core = process._budget_core(process._line_ranking((h, w)), (h, w))[0]
    previous, counts = None, []
    for t, declared in enumerate(LADDER):
        mask = process.cascade_batch_masks(torch.full((2,), t), (h, w), "cpu", support)
        bins = (mask[:, 0] > 0).flatten(1)
        assert not bool((bins & ~support).any()), "a never-acquired bin was kept"
        assert bool(bins[:, core].all()), f"t={t} cut the guaranteed core"
        realised = support.sum(-1).float() / bins.sum(-1).float()
        assert torch.allclose(realised, torch.full_like(realised, declared), rtol=0.1)
        if previous is not None:
            assert not bool((bins & ~previous).any()), f"t={t} re-adds a bin"
        previous = bins
        counts.append(int(bins[0].sum()))
    assert all(a > b for a, b in pairwise(counts)), counts


def test_a_trajectory_family_is_not_budgeted_over_bins() -> None:
    assert _process(-1, "radial").acquired_support(torch.ones(1, 1, 16, 16)) is None


def test_dynamic_training_masks_reproduce_on_resume() -> None:
    """U6: draws are keyed on (seed, step, sample), never the global RNG."""
    support = _centred_support(256, 195).expand(3, -1)
    x = torch.randn(3, 2, 8, 256) * support[:, None, None, :]
    steps = torch.tensor([10, 20, 30])

    def draw(step: int, rng: int) -> torch.Tensor:
        process = _cohort_process(enable_dynamic_mask=True).train()
        torch.manual_seed(rng)
        return process.q_sample(x, steps, step=step)[1]

    first = draw(1234, 0)
    assert torch.equal(first, draw(1234, 99)), "a resumed run must redraw the same masks"
    assert not torch.equal(first, draw(1235, 0)), "the step must key the draw"
    lines = _lines(_cohort_process(), first)
    assert not bool((lines & ~support).any())


def test_realised_r_per_rung_is_recorded_from_the_budget() -> None:
    process = _cohort_process()
    record = process.realised_r_over_acquired((8, 256), [195, 198, 195])
    assert sorted(record) == [195, 198]
    assert record[195][-1] == round(195 / 6, 4) and record[198][0] == 1.0


def test_a_2d_budget_keeps_the_points_core_before_nearer_bins() -> None:
    """PLANTED: a top-rung bin nearer the centre than the core must not displace it.

    Ranked by radial distance alone, the centre bin outranks the corner core bin, and a
    one-bin budget would cut the core.
    """
    cascade = torch.zeros(2, 5, 5, dtype=torch.bool)
    cascade[0] = True
    cascade[1, 0, 0] = cascade[1, 2, 2] = True
    core = torch.zeros(25, dtype=torch.bool)
    core[0] = True
    acquired = torch.zeros(1, 25, dtype=torch.bool)
    acquired[0, :13] = True  # both survivors acquired; budget round(2 * 13 / 25) = 1
    kept = budget_lines(rank_bins(cascade, strict=True, core=core), torch.tensor([1]), acquired)[0]
    assert int(kept.sum()) == 1 and bool(kept[0])
    unranked = budget_lines(rank_bins(cascade, strict=True), torch.tensor([1]), acquired)[0]
    assert not bool(unranked[0]), "the plant must be live: distance alone keeps the centre bin"


@pytest.mark.parametrize("mode", ["replace_freeze_dc", "support_ordered_dc"])
def test_a_2d_family_reverse_loop_keeps_unacquired_bins_zero(mode) -> None:
    """Validation hands a 2-D grid family its ``[B, H * W]`` bins as ``measured_lines``."""
    from tests.unit.models.diffusion import _reverse_phantom as P

    process = _process(-1, family="random")
    hallucinating = P.kspace()
    plane = _support(P.W, 50)[:, None, None, :].float().expand(-1, 1, P.H, P.W)
    support = process.acquired_support(hallucinating * plane)
    assert support.shape == (2, P.H * P.W)
    head = torch.full((2,), len(LADDER) - 1, dtype=torch.long)
    mask = process.cascade_batch_masks(head, (P.H, P.W), "cpu", acquired=support)
    sampler = P.sampler(
        P.Oracle(hallucinating, process),
        mode,
        num_timesteps=len(LADDER),
        sampling_steps=len(LADDER),
    )
    out = sampler.sample(hallucinating * plane * mask, mask, measured_lines=support)
    assert torch.equal(out * (1 - plane), torch.zeros_like(out))
    assert bool((out * plane).abs().sum() > 0)
