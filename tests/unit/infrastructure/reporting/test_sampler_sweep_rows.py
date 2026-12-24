"""``sampler_sweep.json`` -> ``psnr_vs_nfe`` / ``psnr_vs_cfg`` rows, through the aggregator to the panel."""

from __future__ import annotations

import json
from pathlib import Path

from spectramr.infrastructure.reporting.aggregator import aggregate
from spectramr.infrastructure.reporting.plotters.generative import diffusion_diagnostics
from spectramr.infrastructure.reporting.sampler_sweep_rows import headline_psnr, sweep_rows


def _sweep(path: Path, axis: str = "nfe", points=None) -> Path:
    points = points or [
        {"value": 4.0, "metrics": {"psnr": 25.0, "psnr_4x": 30.0, "ssim": 0.8}, "n_cases": 3},
        {"value": 16.0, "metrics": {"psnr": 27.5, "psnr_4x": 31.0}, "n_cases": 3},
    ]
    payload = {
        "provenance": {"axis": axis, "seed": 5, "weights": "best", "weights_iteration": 900},
        "points": points,
    }
    path.write_text(json.dumps(payload))
    return path


def test_headline_psnr_prefers_the_plain_column_then_the_cascade_mean() -> None:
    assert headline_psnr({"psnr": 20.0, "psnr_mean": 21.0, "psnr_8x": 9.0}) == 20.0
    assert headline_psnr({"psnr_mean": 21.0, "psnr_8x": 9.0}) == 21.0
    assert headline_psnr({"psnr_8x": 9.0, "ssim": 0.5}) is None


def test_rows_carry_the_grid_value_as_step_and_the_stamped_provenance(tmp_path) -> None:
    df = sweep_rows(_sweep(tmp_path / "s.json"), "run0", "arm")
    assert list(df["metric"].unique()) == ["psnr_vs_nfe"]
    assert df["step"].tolist() == [4.0, 16.0]
    assert df["value"].tolist() == [25.0, 27.5]  # never the per-R column
    assert set(df["split"]) == {"sweep"}
    assert (df["seed"].unique().tolist(), df["weights_iteration"].unique().tolist()) == ([5], [900])
    cfg = sweep_rows(_sweep(tmp_path / "c.json", axis="cfg"), "run0", "arm")
    assert list(cfg["metric"].unique()) == ["psnr_vs_cfg"]


def test_absent_unreadable_or_unknown_files_give_no_rows(tmp_path) -> None:
    assert sweep_rows(None, "r", "m").empty
    assert sweep_rows(tmp_path / "missing.json", "r", "m").empty
    (tmp_path / "bad.json").write_text("{")
    assert sweep_rows(tmp_path / "bad.json", "r", "m").empty
    assert sweep_rows(_sweep(tmp_path / "x.json", axis="eta"), "r", "m").empty
    no_psnr = [{"value": 4.0, "metrics": {"ssim": 0.5}}]
    assert sweep_rows(_sweep(tmp_path / "n.json", points=no_psnr), "r", "m").empty


def test_the_aggregator_reads_the_sweep_beside_the_test_pass_it_reads(tmp_path) -> None:
    run = tmp_path / "arm"
    run.mkdir()
    (run / "final_eval.json").write_text(json.dumps({"psnr": 26.0}))
    _sweep(run / "sampler_sweep.json")
    df = aggregate(run)
    sweep = df[df["metric"] == "psnr_vs_nfe"]
    assert sweep["step"].tolist() == [4.0, 16.0]
    # an inference re-run is read in preference, and so is its own sweep
    (run / "inference").mkdir()
    (run / "inference" / "final_eval.json").write_text(json.dumps({"psnr": 26.5}))
    assert aggregate(run).query("metric == 'psnr_vs_nfe'").empty
    _sweep(run / "inference" / "sampler_sweep.json", axis="cfg")
    assert aggregate(run).query("metric == 'psnr_vs_cfg'")["step"].tolist() == [4.0, 16.0]


def test_the_diffusion_panel_draws_from_real_sweep_rows(tmp_path) -> None:
    run = tmp_path / "arm"
    run.mkdir()
    (run / "final_eval.json").write_text(json.dumps({"psnr": 26.0}))
    _sweep(run / "sampler_sweep.json")
    out = diffusion_diagnostics.make(
        aggregate(run), tmp_path / "fig" / "diffusion", formats=("png",)
    )
    assert out is not None and out.is_file()


def test_a_sweep_stays_out_of_the_test_phase_but_still_feeds_its_plotter(tmp_path) -> None:
    from spectramr.infrastructure.reporting.comparison.arms import load_arms
    from spectramr.infrastructure.reporting.comparison.metric_selection import discover_metrics

    runs = []
    for name, psnr in (("exp_a_run", 26.0), ("exp_b_run", 27.0)):
        run = tmp_path / name
        run.mkdir()
        (run / "final_eval.json").write_text(json.dumps({"psnr": psnr}))
        _sweep(run / "sampler_sweep.json")
        runs.append(run)
    arms = load_arms(runs, labels=["a", "b"], with_images=False)
    found = discover_metrics(arms, ("test",))
    assert found == {"test": ["psnr"]}
    out = diffusion_diagnostics.make(arms.df, tmp_path / "fig" / "d", formats=("png",))
    assert out is not None and out.is_file()
