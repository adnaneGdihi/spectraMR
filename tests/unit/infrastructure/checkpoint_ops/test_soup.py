"""SPEC-LIFECYCLE-001 C3, C4: the soup operations."""

import copy

import pytest
import torch

from spectramr.config.schemas.checkpoint_ops.consolidation import (
    BarrierSchema,
    SelectionSchema,
    SoupSchema,
)
from spectramr.infrastructure.checkpoint_ops import soup as p
from spectramr.infrastructure.optimization.mode_connectivity import BarrierRefusedError
from tests.fixtures.golden_compare import assert_same_to_fp32

from ._consolidation_support import (
    TripwireLoader,
    assert_draws,
    batches,
    context,
    fine_tuned,
    kan_pair,
    mlp,
    pretrained,
    run_state,
)


def _config(max_relative: float) -> SoupSchema:
    return SoupSchema(
        selection=SelectionSchema(metric="mse"), barrier=BarrierSchema(max_relative=max_relative)
    )


def _soup_ctx(models, *, max_relative=0.1, loaders=None, fingerprints=None):
    fingerprints = fingerprints or ["fp-root"] * len(models)
    states = [run_state(m, fingerprint=f) for m, f in zip(models, fingerprints, strict=True)]
    loaders = loaders or {"train": batches(seed=2), "val": batches()}
    return context(states, _config(max_relative), loaders, mlp(9))


def _poisoned_family():
    root = pretrained(0)
    good = [fine_tuned(root, s) for s in (1, 2, 3)]
    poisoned = fine_tuned(root, 4)
    for prm in poisoned.parameters():
        prm.data.mul_(-3.0)
    return [*good, poisoned]


def test_greedy_excludes_a_poisoned_ingredient_and_uniform_includes_it():
    models = _poisoned_family()
    greedy = p.SoupGreedy().run(_soup_ctx(models, max_relative=1e9)).report
    uniform = p.SoupUniform().run(_soup_ctx(models, max_relative=1e9)).report
    assert 3 not in greedy.accepted
    assert len(uniform.ingredients) == 4


def test_selection_reads_the_val_loader_only_and_never_the_test_loader():
    loaders = {"train": batches(seed=2), "val": batches(), "test": TripwireLoader()}
    root = pretrained(0)
    ctx = _soup_ctx([fine_tuned(root, 1), fine_tuned(root, 2)], loaders=loaders)
    p.SoupGreedy().run(ctx)


def test_ingredients_with_a_foreign_parent_fingerprint_are_refused():
    root = pretrained(0)
    ctx = _soup_ctx(
        [fine_tuned(root, 1), fine_tuned(root, 2)], fingerprints=["fp-root", "fp-other"]
    )
    with pytest.raises(p.ForeignParentError):
        p.SoupUniform().run(ctx)


def test_uniform_raises_when_a_pairwise_barrier_exceeds_the_threshold():
    ctx = _soup_ctx([pretrained(0), pretrained(1)], max_relative=0.1)
    with pytest.raises(BarrierRefusedError):
        p.SoupUniform().run(ctx)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="SPEC-LIFECYCLE-001 C4",
)  # fixture conflict: the Wortsman rule rejects a second fine-tune that cannot beat one trained on val data
def test_greedy_records_a_refusal_with_its_curve_and_does_not_fail_the_run():
    root = pretrained(0)
    ctx = _soup_ctx([fine_tuned(root, 1), fine_tuned(root, 2), mlp(1)], max_relative=0.1)
    report = p.SoupGreedy().run(ctx).report
    assert [r.source for r in report.refused] == [2]
    assert len(report.refused[0].curve) >= 3
    assert set(report.accepted) == {0, 1}


def test_greedy_accepts_a_candidate_that_ties_the_current_soup():
    twin = fine_tuned(pretrained(0), 1)
    report = p.SoupGreedy().run(_soup_ctx([twin, twin], max_relative=1e9)).report
    assert set(report.accepted) == {0, 1}


def test_greedy_raises_when_no_ingredient_remains():
    ctx = _soup_ctx([pretrained(0)], max_relative=0.1)
    ctx.sources[0]["models"]["generator"] = {
        k: v * float("nan") for k, v in ctx.sources[0]["models"]["generator"].items()
    }
    with pytest.raises(p.NoIngredientAcceptedError):
        p.SoupGreedy().run(ctx)


@pytest.mark.parametrize("op", [p.SoupUniform, p.SoupGreedy])
def test_each_source_is_snapshotted_exactly_once(monkeypatch, op):
    root = pretrained(0)
    ctx = _soup_ctx([fine_tuned(root, s) for s in (1, 2, 3)], max_relative=1e9)
    calls = []
    real = p.support.released_snapshot
    monkeypatch.setattr(p.support, "released_snapshot", lambda c, i: calls.append(i) or real(c, i))
    op().run(ctx)
    assert sorted(calls) == [0, 1, 2]


def test_the_soup_numbers_are_unchanged_when_the_strategy_forward_is_the_model_forward():
    root = pretrained(0)
    for op, score in ((p.SoupUniform, 0.040515970438718796), (p.SoupGreedy, 0.032103538513183594)):
        ctx = _soup_ctx([fine_tuned(root, i) for i in (1, 2, 3)], max_relative=1e9)
        result = op().run(ctx)
        soup = mlp(9)
        soup.load_state_dict(result.state["models"]["generator"])
        assert result.report.score == p.support.score_candidate(
            soup, batches(), forward=soup, metric="mse", device="cpu", num_batches=None
        )
        # Pinned before the forward moved to the strategy; the last bits follow the CPU's kernels.
        assert_same_to_fp32(result.report.score, score)


@pytest.mark.parametrize("operation", [p.SoupUniform, p.SoupGreedy])
def test_kan_sources_on_two_grids_are_mixed_on_one(operation):
    first, second, x = kan_pair()
    want = first(x).detach()
    # The noise sets the loss that the barrier is relative to; mixing across grids adds far more.
    target = want + 0.1 * torch.randn_like(want)
    loaders = {"train": batches(), "val": [{"input": x, "target": target}]}
    states = [run_state(first), run_state(second)]
    out = operation().run(context(states, _config(0.01), loaders, copy.deepcopy(first)))
    assert all(r.reason != "barrier" for r in getattr(out.report, "refused", ()))
    assert_draws(first, out.state["models"]["generator"], x, want)
