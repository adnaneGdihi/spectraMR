"""``scripts/kspace_filling/p2_inspect.py``: the ``-O`` lists it builds must extend the run's own lists, never replace them.

``-O`` REPLACES a list value, so an override that named only the judge metrics would silently
drop every metric the arm already scores. That is the planted violation here, next to checks
that the metric names it adds exist in the registry and that the readers find a written run.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import shlex
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "kspace_filling" / "p2_inspect.py"
SPEC = importlib.util.spec_from_file_location("p2_inspect", SCRIPT)
p2 = importlib.util.module_from_spec(SPEC)
sys.modules["p2_inspect"] = p2
SPEC.loader.exec_module(p2)

DECLARED = {
    "model": {
        "model_type": "kspace_cold_diffusion",
        "model_kwargs": {"timesteps": 35, "reverse_sampling_mode": "replace_freeze_dc"},
    },
    "parallel": {"strategy": "deepspeed"},
    "training": {"output_dir": "/runs/a", "diffusion": {"timesteps": 35}},
    "validation": {"scoring": {"compute": ["psnr", "nmse"]}, "cascade": {"levels": [2, 8, 32]}},
}


def _run(root: Path, name: str = "arm_a", declared: dict | None = None) -> Path:
    d = root / name
    (d / "checkpoints/deepspeed/generator/best").mkdir(parents=True)
    (d / "checkpoints/deepspeed/generator/best/mp_rank_00_model_states.pt").write_bytes(b"x")
    (d / "resolved_config.json").write_text(json.dumps({"_declared": declared or DECLARED}))
    return d / "resolved_config.json"


def _pairs(argv: list[str]) -> dict[str, str]:
    assert argv[::2] == ["-O"] * (len(argv) // 2)
    return dict(p.split("=", 1) for p in argv[1::2])


def test_discover_reports_the_fields_the_runbook_picks_an_arm_by(tmp_path: Path) -> None:
    _run(tmp_path)
    [rec] = p2.discover(str(tmp_path))
    assert (rec["arm"], rec["best_ckpt"], rec["strategy"], rec["T_model_kwargs"]) == (
        "arm_a",
        True,
        "deepspeed",
        35,
    )
    assert rec["declares_judge"] is False


@pytest.mark.parametrize(("flag", "added"), [("--judge", p2.JUDGE), ("--gain", p2.GAIN)])
def test_overrides_keep_every_metric_the_run_already_scores(
    tmp_path: Path, capsys, flag: str, added: list[str]
) -> None:
    rc = _run(tmp_path)
    assert p2.main(["overrides", str(rc), flag]) == 0
    pairs = _pairs(shlex.split(capsys.readouterr().out))
    assert json.loads(pairs["validation.scoring.compute"]) == ["psnr", "nmse", *added]
    assert json.loads(pairs["validation.cascade.levels"]) == [1, 2, 8, 32]
    assert pairs["data.emit_heldout_repetitions"] == "true"


def test_a_naive_override_would_have_dropped_the_existing_metrics(tmp_path: Path) -> None:
    pairs = _pairs(p2.override_args(DECLARED, p2.JUDGE))
    naive = json.dumps(p2.JUDGE)  # what `-O validation.scoring.compute=<judge only>` would store
    assert pairs["validation.scoring.compute"] != naive
    assert "psnr" in json.loads(pairs["validation.scoring.compute"])


def test_no_identity_rung_leaves_the_cascade_alone() -> None:
    assert "validation.cascade.levels" not in _pairs(
        p2.override_args(DECLARED, p2.GAIN, identity_rung=False)
    )


def test_a_run_with_no_declared_list_is_refused() -> None:
    with pytest.raises(SystemExit):
        p2.override_args({"validation": {"scoring": {}}}, p2.JUDGE)


def test_metric_names_exist_in_the_registry() -> None:
    from spectramr.core.metrics.heldout_ring_judge import HELDOUT_RING_METRICS
    from spectramr.core.metrics.input_noise_gain import INPUT_NOISE_GAIN_METRICS

    assert set(p2.JUDGE) <= set(HELDOUT_RING_METRICS)
    assert set(p2.GAIN) == {n for n in INPUT_NOISE_GAIN_METRICS if n.endswith("_measured")}


def test_yaml_rebases_outputs_and_extends_the_list(tmp_path: Path) -> None:
    rc = _run(tmp_path)
    out = tmp_path / "p23.yaml"
    args = p2.build_parser().parse_args(
        ["yaml", str(rc), str(out), "--root", "/fresh", "--legacy-t", "29"]
    )
    p2.make_yaml(args)
    d = json.loads(out.read_text())
    assert d["training"]["output_dir"] == "/fresh"
    assert set(p2.JUDGE) <= set(d["validation"]["scoring"]["compute"])
    assert d["model"]["model_kwargs"]["legacy_checkpoint_timesteps"] == 29


def test_cols_and_evalcols_read_what_a_pass_wrote(tmp_path: Path) -> None:
    run = tmp_path / "run"
    (run / "logs").mkdir(parents=True)
    with (run / "logs" / "validation_metrics.csv").open("w", newline="") as h:
        w = csv.writer(h)
        w.writerows([["step", "ring_heldout_slope_mid1_measured_1x"], [1, 0.9], [2, 0.97]])
    (run / "inference" / "override_ab").mkdir(parents=True)
    (run / "inference" / "override_ab" / "final_eval.json").write_text(
        json.dumps(
            {"ring_input_noise_gain_mid1_measured_8x": {"c1": 0.2, "c2": 0.4}, "psnr": {"c1": 30}}
        )
    )
    [col] = p2.cols(str(run), r"heldout_slope")
    assert col.endswith("ring_heldout_slope_mid1_measured_1x\t0.97")
    [ev] = p2.evalcols(str(run), r"input_noise_gain")
    assert ev.split("\t")[1:] == ["ring_input_noise_gain_mid1_measured_8x", "0.3", "2"]


def test_an_empty_read_fails_loudly(tmp_path: Path, capsys) -> None:
    (tmp_path / "inference" / "x").mkdir(parents=True)
    (tmp_path / "inference" / "x" / "final_eval.json").write_text(json.dumps({"psnr": {"c": 1.0}}))
    assert p2.main(["evalcols", str(tmp_path), "_1x$"]) == 1
    assert "no evalcols match" in capsys.readouterr().err
    assert p2.main(["cols", str(tmp_path), "anything"]) == 1


def test_the_identity_rung_is_refused_where_the_ladder_cannot_hold_it() -> None:
    no_rung = {**DECLARED, "undersampling": {"acceleration_range": [2.0, 4.0, 8.0]}}
    with pytest.raises(SystemExit, match="no rung 1"):
        p2.override_args(no_rung, p2.JUDGE)
    p2.override_args(no_rung, p2.JUDGE, identity_rung=False)
    ok = {**DECLARED, "undersampling": {"acceleration_range": [1.0, 2.0]}}
    assert p2.override_args(ok, p2.JUDGE)
    with pytest.raises(SystemExit, match="base_acceleration"):
        p2.override_args({**DECLARED, "undersampling": {"base_acceleration": 2.0}}, p2.GAIN)
