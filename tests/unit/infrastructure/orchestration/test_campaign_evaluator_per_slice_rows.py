"""``CampaignEvaluator`` reads per-slice rows, and refuses pass rows as samples (#2478).

Before this, an arm with no per-sample NPZ had each metric's whole column of
``validation_metrics.csv`` (one row per validation pass) averaged, bootstrapped
and paired position by position with another arm's passes. These tests pin the
replacement: per-slice rows paired on slice identity and reduced to subjects,
and a refusal when an arm has nothing but pass rows.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from spectramr.config.schemas.campaign import EvaluationConfigSchema
from spectramr.infrastructure.orchestration.campaign_evaluator import CampaignEvaluator
from spectramr.infrastructure.orchestration.campaign_state import CampaignState
from spectramr.infrastructure.orchestration.campaign_status import ExperimentStatus

SUBJECTS, SLICES = 5, 6
HEADER = [
    "iteration",
    "epoch",
    "batch_index",
    "n_samples",
    "subject_id",
    "contrast",
    "slice_index",
    "repetition_group",
    "file_id",
    "val_psnr",
]


def _pass_rows(run: Path, psnrs: list[float]) -> Path:
    path = run / "logs" / "validation_metrics.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["iteration", "val_psnr"])
        writer.writerows([[1000 * (i + 1), p] for i, p in enumerate(psnrs)])
    return path


def _slice_rows(
    run: Path,
    offset: float,
    seed: int,
    best: int = 2000,
    *,
    rows: Path | None = None,
    passes: tuple[tuple[int, float], ...] = ((1000, -5.0), (2000, 0.0)),
) -> None:
    """Passes of per-slice rows in a shuffled order, early stopping at ``best``."""
    rng = np.random.default_rng(seed)
    keys = [(s, z) for s in range(SUBJECTS) for z in range(SLICES)]
    path = rows or run / "logs" / "validation_batches.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER)
        for iteration, shift in passes:
            for batch_index, j in enumerate(rng.permutation(len(keys))):
                s, z = keys[j]
                value = 25.0 + 2.0 * s + z + offset + shift + rng.normal(0.0, 0.05)
                writer.writerow([iteration, 0, batch_index, 1, f"s{s}", "T1", z, "", "f", value])
    (run / "final_metrics.json").write_text(json.dumps({"early_stopping_best_iteration": best}))


def _state(tmp_path: Path, arms: dict[str, Path]) -> CampaignState:
    state = CampaignState(campaign_name="c", campaign_dir=str(tmp_path))
    for i, (name, run) in enumerate(arms.items()):
        csv_path = run / "logs" / "validation_metrics.csv"
        state.experiments.append(
            ExperimentStatus(
                name=name,
                config_path=f"{name}.yaml",
                role="baseline" if i == 0 else "variant",
                status="completed",
                checkpoint_path=str(run / "best.pt"),
                output_dir=str(run),
                metrics_csv_path=str(csv_path) if csv_path.exists() else None,
            )
        )
    return state


def _evaluator() -> CampaignEvaluator:
    return CampaignEvaluator(
        EvaluationConfigSchema(metrics=["psnr"], n_bootstrap=200, per_sample_inference=False)
    )


def test_only_pass_rows_is_refused_naming_the_issue(tmp_path: Path) -> None:
    """Planted violation: the shape #2478 reported, two arms with pass rows only."""
    a, b = tmp_path / "a", tmp_path / "b"
    _pass_rows(a, [20.0, 25.0, 26.0])
    _pass_rows(b, [21.0, 24.0])
    with pytest.raises(ValueError, match=r"passes are not samples.*#2478"):
        _evaluator().evaluate(_state(tmp_path, {"a": a, "b": b}))


def test_the_refusal_reaches_the_campaign_evaluate_command(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The production path: ``spectramr campaign evaluate`` exits non-zero and says why."""
    from argparse import Namespace

    from spectramr.cli.commands.campaign_evaluate import campaign_evaluate

    a, b = tmp_path / "a", tmp_path / "b"
    _pass_rows(a, [20.0, 25.0, 26.0])
    _pass_rows(b, [21.0, 24.0])
    _state(tmp_path, {"a": a, "b": b}).save()
    assert campaign_evaluate(Namespace(campaign_dir=str(tmp_path), latex=False)) == 1
    assert "#2478" in caplog.text and "passes are not samples" in caplog.text


def test_per_slice_rows_are_paired_by_subject_at_the_selected_pass(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for run in (a, b):
        _pass_rows(run, [20.0, 25.0])
    _slice_rows(a, 0.0, seed=1)
    _slice_rows(b, 0.4, seed=2)
    report = _evaluator().evaluate(_state(tmp_path, {"a": a, "b": b}))

    board = report.leaderboard.set_index("experiment")
    assert board.loc["a", "n"] == SUBJECTS and board.loc["a", "unit"] == "subjects"
    assert board.loc["a", "iteration"] == 2000
    assert board.loc["a", "nonfinite_dropped"] == 0
    # Mean over subjects of the 2000-iteration pass, not over passes or the 1000 pass.
    expected_a = 25.0 + 2.0 * np.mean(range(SUBJECTS)) + np.mean(range(SLICES))
    assert board.loc["a", "mean"] == pytest.approx(expected_a, abs=0.05)

    (pair,) = report.pairwise_results
    assert pair.paired_ttest["mean_diff"] == pytest.approx(-0.4, abs=0.05)
    assert pair.paired_ttest["p_value"] < 1e-3
    assert pair.provenance["n_subjects"] == SUBJECTS
    assert pair.provenance["n_slices_paired"] == SUBJECTS * SLICES
    assert report.significance_matrix["psnr"].loc["a", "b"] < 1e-3


def test_an_arm_with_only_pass_rows_beside_row_arms_is_refused(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _pass_rows(a, [20.0, 25.0])
    _slice_rows(a, 0.0, seed=1)
    _pass_rows(b, [21.0, 24.0])
    with pytest.raises(ValueError, match=r"\['b'\] have only validation_metrics.csv"):
        _evaluator().evaluate(_state(tmp_path, {"a": a, "b": b}))


def test_discovery_records_the_rank_files_the_evaluator_reads(tmp_path: Path) -> None:
    """The production path: ``_discover_results`` finds the rows, the evaluator uses them."""
    from spectramr.infrastructure.orchestration.campaign_orchestrator import (
        CampaignOrchestrator,
    )

    a, b = tmp_path / "a", tmp_path / "b"
    for seed, run in enumerate((a, b)):
        _pass_rows(run, [20.0, 25.0])
        _slice_rows(run, 0.3 * seed, seed=seed)
    (b / "logs" / "validation_batches.csv").rename(b / "logs" / "validation_batches_rank1.csv")
    state = CampaignState(campaign_name="c", campaign_dir=str(tmp_path))
    orchestrator = CampaignOrchestrator.__new__(CampaignOrchestrator)
    for name, run in (("a", a), ("b", b)):
        exp = ExperimentStatus(
            name=name,
            config_path=f"{name}.yaml",
            status="completed",
            checkpoint_path=str(run / "best.pt"),
            output_dir=str(run),
        )
        orchestrator._discover_results(exp)
        state.experiments.append(exp)
    assert [Path(p).name for p in state.experiments[1].slice_rows_paths] == [
        "validation_batches_rank1.csv"
    ]
    restored = ExperimentStatus.model_validate(state.experiments[1].model_dump())
    assert restored.slice_rows_paths == state.experiments[1].slice_rows_paths
    (pair,) = _evaluator().evaluate(state).pairwise_results
    assert pair.provenance["n_subjects"] == SUBJECTS


def test_npz_arms_and_row_arms_are_not_mixed(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    _slice_rows(a, 0.0, seed=1)
    b.mkdir()
    npz = b / "per_sample_metrics.npz"
    np.savez(npz, psnr=np.linspace(20.0, 30.0, 10))
    state = _state(tmp_path, {"a": a, "b": b})
    state.experiments[1].per_sample_metrics_path = str(npz)
    with pytest.raises(ValueError, match="cannot be paired"):
        _evaluator().evaluate(state)


KEYED = ("replace_freeze_dc_t0", "measurement")


def _keyed_rows(run: Path, offset: float, seed: int, val_offset: float = -50.0) -> Path:
    """An ``inference/reverse_<mode>_<obs>/`` pass: validation rows in ``logs/``, test rows in ``test/``.

    The two splits score differently, so a reader of the wrong one is visible.
    """
    keyed = run / "inference" / f"reverse_{KEYED[0]}_{KEYED[1]}"
    _slice_rows(keyed, val_offset, seed=seed + 100, best=2000)
    rows = keyed / "test" / "validation_batches.csv"
    _slice_rows(keyed, offset, seed=seed, rows=rows, passes=((2000, 0.0),))
    return keyed


def test_a_reverse_mode_reads_every_arm_from_its_keyed_pass(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for run, (off, seed) in ((a, (0.0, 1)), (b, (0.4, 2))):
        _slice_rows(run, off, seed=seed)
    _keyed_rows(a, 10.0, seed=3)
    _keyed_rows(b, 10.4, seed=4)
    state = _state(tmp_path, {"a": a, "b": b})
    default = _evaluator().evaluate(state)
    evaluator = CampaignEvaluator(
        EvaluationConfigSchema(metrics=["psnr"], n_bootstrap=200, per_sample_inference=False),
        reverse_mode=KEYED[0],
        reverse_observed_input=KEYED[1],
    )
    keyed = evaluator.evaluate(state)
    shift = keyed.leaderboard.set_index("experiment")["mean"] - default.leaderboard.set_index(
        "experiment"
    )["mean"]
    assert np.allclose(shift.to_numpy(), 10.0, atol=0.1)
    assert keyed.reverse_pass == "inference/reverse_replace_freeze_dc_t0_measurement"
    assert keyed.to_dict()["reverse_pass"] == keyed.reverse_pass
    assert "reverse_pass" not in default.to_dict()
    assert (
        "Test split read from: <arm>/inference/reverse_replace_freeze_dc_t0_measurement/test/"
        in keyed.summary
    )


def test_a_reverse_mode_ranks_on_the_keyed_test_split_not_its_validation_rows(
    tmp_path: Path,
) -> None:
    """Planted: a's keyed validation rows win, its keyed test rows lose."""
    a, b = tmp_path / "a", tmp_path / "b"
    for run, seed in ((a, 1), (b, 2)):
        _slice_rows(run, 0.0, seed=seed)
    _keyed_rows(a, 0.0, seed=3, val_offset=20.0)
    _keyed_rows(b, 3.0, seed=4, val_offset=0.0)
    report = CampaignEvaluator(
        EvaluationConfigSchema(metrics=["psnr"], n_bootstrap=200, per_sample_inference=False),
        reverse_mode=KEYED[0],
        reverse_observed_input=KEYED[1],
    ).evaluate(_state(tmp_path, {"a": a, "b": b}))
    means = report.leaderboard.set_index("experiment")["mean"]
    assert means["b"] - means["a"] == pytest.approx(3.0, abs=0.1)


def test_an_arm_without_the_keyed_pass_is_refused_not_read_from_its_default_rows(
    tmp_path: Path,
) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for run, seed in ((a, 1), (b, 2)):
        _slice_rows(run, 0.0, seed=seed)
    _keyed_rows(a, 0.0, seed=3)
    evaluator = CampaignEvaluator(
        EvaluationConfigSchema(metrics=["psnr"], per_sample_inference=False),
        reverse_mode=KEYED[0],
        reverse_observed_input=KEYED[1],
    )
    with pytest.raises(ValueError, match=r"b: no test-split per-slice rows under .*reverse_replace"):
        evaluator.evaluate(_state(tmp_path, {"a": a, "b": b}))


def test_a_reverse_mode_refuses_what_cannot_honour_it() -> None:
    with pytest.raises(ValueError, match="observed-input override needs the reverse mode"):
        CampaignEvaluator(reverse_observed_input="state")
    with pytest.raises(ValueError, match="per_sample_inference"):
        CampaignEvaluator(
            EvaluationConfigSchema(per_sample_inference=True), reverse_mode="additive"
        )


def test_campaign_evaluate_takes_the_reverse_flags_as_choices() -> None:
    from spectramr.cli.app import build_parser

    parser = build_parser()
    args = parser.parse_args(["campaign", "evaluate", "/c"])
    assert (args.reverse_mode, args.reverse_observed_input) == (None, None)
    args = parser.parse_args(
        ["campaign", "evaluate", "/c", "--reverse-mode", KEYED[0], "--reverse-observed-input", KEYED[1]]
    )
    assert (args.reverse_mode, args.reverse_observed_input) == KEYED
    for bad in (["--reverse-mode", "bogus"], ["--reverse-observed-input", "raw"]):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(["campaign", "evaluate", "/c", *bad])
        assert exc.value.code == 2


def test_campaign_evaluate_with_an_unread_pass_exits_non_zero(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The production path: the flag reaches the evaluator, which refuses the missing pass."""
    from argparse import Namespace

    from spectramr.cli.commands.campaign_evaluate import campaign_evaluate

    a, b = tmp_path / "a", tmp_path / "b"
    for run, seed in ((a, 1), (b, 2)):
        _slice_rows(run, 0.0, seed=seed)
    _state(tmp_path, {"a": a, "b": b}).save()
    args = Namespace(
        campaign_dir=str(tmp_path), latex=False, reverse_mode="additive", reverse_observed_input=None
    )
    assert campaign_evaluate(args) == 1
    assert "inference/reverse_additive" in caplog.text


def test_a_pooled_column_without_its_sums_is_unavailable_not_fatal(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A judge column logged without ``_num``/``_den`` cannot be pooled; the rest still report."""
    import pandas as pd

    selector = "heldout_slope_dev_unmeasured"
    a, b = tmp_path / "a", tmp_path / "b"
    for run, (offset, seed) in ((a, (0.0, 1)), (b, (0.4, 2))):
        _pass_rows(run, [20.0, 25.0])
        _slice_rows(run, offset, seed=seed)
        rows = run / "logs" / "validation_batches.csv"
        frame = pd.read_csv(rows)
        frame[f"val_{selector}"] = 0.1
        frame.to_csv(rows, index=False)
    evaluator = CampaignEvaluator(
        EvaluationConfigSchema(
            metrics=["psnr", selector], n_bootstrap=200, per_sample_inference=False
        )
    )
    report = evaluator.evaluate(_state(tmp_path, {"a": a, "b": b}))
    assert "psnr" in report.significance_matrix
    assert "no _num/_den sum columns" in caplog.text


OVERRIDE_PASS = "override_0123456789"


def test_an_inference_pass_reads_every_arm_from_that_pass_s_test_split(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for run, (off, seed) in ((a, (0.0, 1)), (b, (0.4, 2))):
        _slice_rows(run, off, seed=seed)
        _keyed_rows(run, 10.0 + off, seed=seed + 2)  # a reverse pass, not the one asked for
        chosen = run / "inference" / OVERRIDE_PASS
        _slice_rows(chosen, -50.0, seed=seed + 10, best=2000)  # its validation rows: never read
        rows = chosen / "test" / "validation_batches.csv"
        _slice_rows(chosen, 20.0 + off, seed=seed, rows=rows, passes=((2000, 0.0),))
    state = _state(tmp_path, {"a": a, "b": b})
    default = _evaluator().evaluate(state)
    evaluator = CampaignEvaluator(
        EvaluationConfigSchema(metrics=["psnr"], n_bootstrap=200, per_sample_inference=False),
        inference_pass=OVERRIDE_PASS,
    )
    chosen_report = evaluator.evaluate(state)
    shift = chosen_report.leaderboard.set_index("experiment")["mean"] - default.leaderboard.set_index(
        "experiment"
    )["mean"]
    assert np.allclose(shift.to_numpy(), 20.0, atol=0.1)
    assert chosen_report.reverse_pass == f"inference/{OVERRIDE_PASS}"
    assert f"Test split read from: <arm>/inference/{OVERRIDE_PASS}/test/" in chosen_report.summary


def test_an_inference_pass_an_arm_lacks_is_refused_by_name(tmp_path: Path) -> None:
    a, b = tmp_path / "a", tmp_path / "b"
    for run, (off, seed) in ((a, (0.0, 1)), (b, (0.4, 2))):
        _slice_rows(run, off, seed=seed)
    rows = a / "inference" / OVERRIDE_PASS / "test" / "validation_batches.csv"
    _slice_rows(a / "inference" / OVERRIDE_PASS, 1.0, seed=3, rows=rows, passes=((2000, 0.0),))
    evaluator = CampaignEvaluator(
        EvaluationConfigSchema(metrics=["psnr"], n_bootstrap=200, per_sample_inference=False),
        inference_pass=OVERRIDE_PASS,
    )
    with pytest.raises(ValueError, match=rf"b: no test-split per-slice rows under .*{OVERRIDE_PASS}"):
        evaluator.evaluate(_state(tmp_path, {"a": a, "b": b}))


@pytest.mark.parametrize(
    ("kw", "why"),
    [
        ({"inference_pass": "logs"}, "is not a keyed pass"),
        ({"inference_pass": "override_x/../../a"}, "is not a keyed pass"),
        ({"inference_pass": OVERRIDE_PASS, "reverse_mode": "additive"}, "drop --reverse-mode"),
    ],
)
def test_an_inference_pass_that_names_no_keyed_pass_is_refused(kw, why) -> None:
    with pytest.raises(ValueError, match=why):
        CampaignEvaluator(**kw)


def test_campaign_evaluate_takes_an_inference_pass() -> None:
    from spectramr.cli.app import build_parser

    args = build_parser().parse_args(["campaign", "evaluate", "/c", "--inference-pass", OVERRIDE_PASS])
    assert args.inference_pass == OVERRIDE_PASS


def test_the_refusal_no_longer_asks_for_batch_size_one(tmp_path: Path) -> None:
    """Rows are per slice at any validation batch size, so the remedy names only the knob."""
    a, b = tmp_path / "a", tmp_path / "b"
    _pass_rows(a, [20.0, 25.0])
    _pass_rows(b, [21.0, 24.0])
    with pytest.raises(ValueError) as caught:
        _evaluator().evaluate(_state(tmp_path, {"a": a, "b": b}))
    assert "validation.per_batch_rows" in str(caught.value)
    assert "batch_size: 1" not in str(caught.value)
