"""The held-out test pass turns per-slice rows into the report's ``final_eval.json`` shape."""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from spectramr.pipelines.test_pass_rows import case_id, final_eval_from_rows
from tests.fixtures.pipeline_source import pipeline_source


def _write(path: Path, rows: list[dict]) -> Path:
    header = list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _row(i, psnr, **extra):
    return {
        "iteration": 0,
        "epoch": 0,
        "batch_index": i,
        "n_samples": 1,
        "subject_id": "s1",
        "contrast": "T1",
        "slice_index": i,
        "repetition_group": "g",
        "file_id": "f",
        "val_psnr": psnr,
        **extra,
    }


def test_importing_the_pass_does_not_import_the_report():
    """Every launch imports this module for its refusal checks; the report brings in pyplot."""
    code = (
        "import sys, spectramr.pipelines.test_pass;"
        "print('spectramr.infrastructure.reporting.test_split.report' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().endswith("False")


def test_rows_become_metric_by_case_with_the_split_prefix_stripped(tmp_path):
    rows = _write(tmp_path / "r.csv", [_row(0, 20.0), _row(1, 22.0)])
    out = final_eval_from_rows(rows)
    assert out == {"psnr": {"s1/T1/f/0": 20.0, "s1/T1/f/1": 22.0}}


def test_a_non_finite_value_is_left_out_not_zeroed(tmp_path):
    rows = _write(tmp_path / "r.csv", [_row(0, 20.0), _row(1, "nan")])
    assert final_eval_from_rows(rows) == {"psnr": {"s1/T1/f/0": 20.0}}


def test_identifier_columns_are_never_metrics(tmp_path):
    out = final_eval_from_rows(_write(tmp_path / "r.csv", [_row(0, 20.0)]))
    assert set(out) == {"psnr"}


def test_the_same_slice_gets_the_same_id_in_every_arm():
    assert case_id(_row(3, 1.0)) == case_id(_row(3, 99.0))


def test_a_row_without_identifiers_falls_back_to_its_batch_index():
    assert case_id({"batch_index": "7"}) == "batch7"


class _Loop:
    """A stand-in loop whose ``evaluate`` writes the rows a real test pass would."""

    def __init__(self, out_dir_holder, seen):
        self.holder, self.seen = out_dir_holder, seen

    def evaluate(self, *, iteration, epoch, csv_file, split):
        self.seen.update(split=split, sinks=dict(self.holder.sinks_during))
        _write(Path(csv_file).parent / "validation_batches.csv", [_row(0, 21.0), _row(1, 23.0)])
        return {"val_psnr": 22.0}


class _Strategy:
    _test_session_writer: Any = None
    exports_session_outputs = False

    def __init__(self):
        self._per_case_metric_sink = object()
        self._report_case_recorder = object()
        self.snapshot_session = object()
        self.sinks_during = {}


def _config(tmp_path):
    return SimpleNamespace(
        data=SimpleNamespace(source=SimpleNamespace(test_index_path="test.json")),
        validation=None,
    )


def test_a_test_pass_writes_final_eval_and_leaves_the_report_sinks_as_it_found_them(tmp_path):
    import json

    from spectramr.pipelines.test_pass import run_test_pass

    strategy, seen = _Strategy(), {}
    sink, recorder = strategy._per_case_metric_sink, strategy._report_case_recorder
    session = strategy.snapshot_session

    class Loop(_Loop):
        def evaluate(self, **kw):
            assert strategy.snapshot_session is None, "a test batch must not become a val snapshot"
            strategy.sinks_during = {
                "sink": strategy._per_case_metric_sink,
                "recorder": strategy._report_case_recorder,
            }
            return super().evaluate(**kw)

    stale = tmp_path / "test"
    stale.mkdir()
    _write(
        stale / "validation_batches.csv", [_row(9, 1.0)]
    )  # a rerun's leftover must not be scored
    pipeline = type("P", (), {"data_loaders": {"test": object()}})()
    summary = run_test_pass(
        Loop(strategy, seen),
        pipeline,
        strategy,
        _config(tmp_path),
        tmp_path,
        iteration=5,
        weights="best",
        weights_iteration=3,
    )
    assert seen["split"] == "test"
    assert seen["sinks"] == {"sink": None, "recorder": None}
    assert (strategy._per_case_metric_sink, strategy._report_case_recorder) == (sink, recorder)
    assert strategy.snapshot_session is session
    assert json.loads((tmp_path / "final_eval.json").read_text()) == {
        "psnr": {"s1/T1/f/0": 21.0, "s1/T1/f/1": 23.0}
    }
    assert (summary["n_cases"], summary["weights"]) == (2, "best")
    written = json.loads((tmp_path / "test_metrics.json").read_text())
    assert (written["iteration"], written["weights_iteration"]) == (5, 3)


def test_a_declared_test_set_with_no_loader_raises(tmp_path):
    import pytest

    from spectramr.pipelines.test_pass import run_test_pass

    pipeline = type("P", (), {"data_loaders": {}})()
    with pytest.raises(ValueError, match="no test loader"):
        run_test_pass(
            None,
            pipeline,
            _Strategy(),
            _config(tmp_path),
            tmp_path,
            iteration=0,
            weights="best",
        )


def test_an_arm_without_a_test_set_is_not_scored(tmp_path):
    from spectramr.pipelines.test_pass import run_test_pass

    bare = SimpleNamespace(data=SimpleNamespace(source=SimpleNamespace(test_index_path=None)))
    assert run_test_pass(None, None, None, bare, tmp_path, iteration=0, weights="final") is None
    assert not (tmp_path / "final_eval.json").exists()


def _hook(monkeypatch, result, *, sanity=False, declared=True, trigger="train_end", strategy=None):
    from spectramr.pipelines import test_pass
    from spectramr.pipelines.training import post_run

    calls = []
    monkeypatch.setattr(
        test_pass,
        "run_test_pass",
        lambda *a, **kw: calls.append(kw) or {"metrics": {"psnr": 1.0}},
    )
    cfg = SimpleNamespace(
        data=SimpleNamespace(
            source=SimpleNamespace(
                test_index_path="t.json" if declared else None, test_pass=trigger
            )
        )
    )
    post_run._run_held_out_test_pass(
        None, None, strategy, cfg, {"run_output_dir": "/tmp/x"}, result, is_sanity_check=sanity
    )
    return calls


def test_test_pass_infer_skips_the_end_of_training_pass(monkeypatch):
    result = {"success": True, "best_weights_restored": True, "iterations_completed": 9}
    assert _hook(monkeypatch, result, trigger="infer") == []


def test_test_pass_infer_is_scored_by_a_validate_only_run(monkeypatch):
    """`infer --test-split` is a validate-only run; it must reach the test pass."""
    result = {"success": True, "validate_only": True, "resumed_step": 7, "weights": "ckpt"}
    assert len(_hook(monkeypatch, result, trigger="infer")) == 1


def test_a_finished_run_is_tested_and_its_result_carries_the_numbers(monkeypatch):
    result = {"success": True, "best_weights_restored": True, "iterations_completed": 9}
    calls = _hook(monkeypatch, result)
    assert calls[0]["weights"] == "best" and result["test_metrics"] == {"psnr": 1.0}


def test_restored_best_weights_name_their_own_step_not_the_last_one(monkeypatch):
    """Planted: test_metrics said iteration 84001 for weights restored from step 54000."""
    result = {"success": True, "best_weights_restored": True, "iterations_completed": 84001,
              "best_iteration": 54000}
    assert _hook(monkeypatch, result)[0]["weights_iteration"] == 54000
    final = {"success": True, "best_weights_restored": False, "best_iteration": 54000}
    assert _hook(monkeypatch, final)[0]["weights_iteration"] is None


def test_a_run_without_restored_best_weights_says_it_scored_the_final_ones(monkeypatch):
    calls = _hook(monkeypatch, {"success": True, "best_weights_restored": False})
    assert calls[0]["weights"] == "final"


def test_a_validate_only_run_names_the_checkpoint_it_loaded(monkeypatch):
    result = {"success": True, "validate_only": True, "weights": "ckpt.pt", "resumed_step": 46080,
              "iterations_completed": 0}
    calls = _hook(monkeypatch, result)
    assert calls[0]["weights"] == "ckpt.pt"
    # Planted: a validate-only pass was stamped iteration 0 with no weights step.
    assert (calls[0]["iteration"], calls[0]["weights_iteration"]) == (46080, 46080)


def test_nothing_is_tested_for_a_yield_a_failure_a_sanity_run_or_an_undeclared_set(monkeypatch):
    assert _hook(monkeypatch, {"wall_clock_yield": True}) == []
    assert _hook(monkeypatch, {"success": False}) == []
    assert _hook(monkeypatch, {"success": True}, sanity=True) == []
    assert _hook(monkeypatch, {"success": True}, declared=False) == []


def test_the_test_pass_attaches_a_slice_writer_and_writes_the_report(tmp_path):
    from spectramr.pipelines.test_pass import run_test_pass

    strategy, seen = _Strategy(), {}

    class Loop(_Loop):
        def evaluate(self, **kw):
            seen["writer"] = strategy._test_slice_writer
            return super().evaluate(**kw)

    pipeline = type("P", (), {"data_loaders": {"test": object()}})()
    run_test_pass(Loop(strategy, seen), pipeline, strategy, _config(tmp_path), tmp_path, iteration=1, weights="w")
    assert seen["writer"] is not None and strategy._test_slice_writer is None
    # The test pass writes tables and a figure; the run's hub page renders them (3d474ab081).
    assert (tmp_path / "test" / "distributions.png").is_file()
    assert (tmp_path / "test" / "summary_by_group.csv").is_file()


def test_a_posterior_ensemble_arm_gets_a_variance_writer_that_is_detached_afterwards(tmp_path):
    import json

    import torch

    from spectramr.pipelines.test_pass import run_test_pass

    strategy, seen = _Strategy(), {}
    config = _config(tmp_path)
    config.validation = SimpleNamespace(
        export_kspace=False, sampling=SimpleNamespace(ensemble_samples=3)
    )

    class Loop(_Loop):
        def evaluate(self, **kw):
            strategy._test_variance_writer.observe(
                torch.randn(3, 1, 1, 4, 4), batch_data=None, batch_index=0, rung="R4"
            )
            return super().evaluate(**kw)

    pipeline = type("P", (), {"data_loaders": {"test": object()}})()
    run_test_pass(Loop(strategy, seen), pipeline, strategy, config, tmp_path, iteration=1, weights="w")
    assert strategy._test_variance_writer is None
    assert len(list((tmp_path / "test" / "variance_maps").glob("*_variance.npy"))) == 1
    assert json.loads((tmp_path / "test_metrics.json").read_text())["variance_maps"]["n"] == 1


def test_session_outputs_are_written_only_by_a_strategy_that_has_them(tmp_path):
    import json

    import numpy as np

    from spectramr.pipelines.test_pass import run_test_pass

    strategy, seen = _Strategy(), {}
    strategy.exports_session_outputs = True
    config = _config(tmp_path)
    config.model = SimpleNamespace(model_type="m")

    class Loop(_Loop):
        def evaluate(self, **kw):
            field = (np.zeros((2, 2), np.float32), "ms", "T1")
            strategy._test_session_writer.add("item", {"t1_ms": field}, {})
            return super().evaluate(**kw)

    pipeline = type("P", (), {"data_loaders": {"test": object()}})()
    run_test_pass(Loop(strategy, seen), pipeline, strategy, config, tmp_path, iteration=1, weights="w")
    assert strategy._test_session_writer is None
    assert (tmp_path / "test" / "session_outputs" / "item.h5").is_file()
    assert json.loads((tmp_path / "test_metrics.json").read_text())["session_outputs"]["n"] == 1


def test_a_poisoned_test_input_refuses_to_report(tmp_path):
    import pytest

    from spectramr.pipelines.test_pass import run_test_pass

    strategy = _Strategy()

    class Loop(_Loop):
        def evaluate(self, **kw):
            strategy._test_slice_writer.poisoned = "the test input equals the target"
            return super().evaluate(**kw)

    pipeline = type("P", (), {"data_loaders": {"test": object()}})()
    with pytest.raises(ValueError, match="refusing to report"):
        run_test_pass(Loop(strategy, {}), pipeline, strategy, _config(tmp_path), tmp_path, iteration=1, weights="w")
    assert not (tmp_path / "final_eval.json").exists()


def _export_config(*, export: bool, test_set: bool = True, test_pass: str = "train_end"):
    return SimpleNamespace(
        data=SimpleNamespace(
            source=SimpleNamespace(
                test_index_path="test.json" if test_set else None, test_pass=test_pass
            ),
            target_mode="rep_pair",
            coils=SimpleNamespace(whitening=SimpleNamespace(enabled=True)),
        ),
        validation=SimpleNamespace(export_kspace=export, sampling=None),
    )


class _ExportingStrategy(_Strategy):
    def kspace_export_blocker(self):
        return None


def _exporting_loop(strategy, seen):
    import torch

    from spectramr.infrastructure.training.strategies.mixins.test_kspace_feed import (
        feed_kspace_exporter,
    )

    class Loop(_Loop):
        def evaluate(self, **kw):
            exporter = vars(strategy).get("_test_kspace_exporter")
            seen["exporter"] = exporter
            if exporter is not None:
                k = torch.complex(torch.randn(1, 2, 8, 8), torch.randn(1, 2, 8, 8))
                for s in range(3):
                    feed_kspace_exporter(
                        exporter,
                        prediction=k,
                        target=k + 1j,
                        mask=torch.ones(1, 1, 1, 8),
                        batch_data={"file_id": ["f"], "slice_index": torch.tensor([s])},
                        rung="R8",
                        applied={"kspace_scale": "batch_kspace_scale", "log_decompressed": True,
                                 "unwhitened": True},
                    )
            return super().evaluate(**kw)

    return Loop(strategy, seen)


def _run(tmp_path, config, strategy=None, seen=None):
    from spectramr.pipelines.test_pass import run_test_pass

    strategy = strategy or _ExportingStrategy()
    seen = {} if seen is None else seen
    pipeline = type("P", (), {"data_loaders": {"test": object()}})()
    return run_test_pass(
        _exporting_loop(strategy, seen), pipeline, strategy, config, tmp_path, iteration=1,
        weights="w",
    )


def _tree(root):
    return {
        str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_the_knob_off_writes_byte_identical_outputs_and_no_new_file(tmp_path):
    seen = {}
    # One run-dir name: the report prints it.
    _run(tmp_path / "bare" / "run", _config(tmp_path), seen=seen)
    _run(tmp_path / "off" / "run", _export_config(export=False))
    bare, off = _tree(tmp_path / "bare" / "run"), _tree(tmp_path / "off" / "run")
    assert off == bare
    assert seen["exporter"] is None and not any("kspace_export" in name for name in off)


def test_the_knob_on_exports_complex64_volumes_and_stamps_the_test_summary(tmp_path):
    import json

    import numpy as np

    from spectramr.data.plane.writers.kspace_export import read_kspace_volume

    strategy, seen = _ExportingStrategy(), {}
    summary = _run(tmp_path, _export_config(export=True), strategy, seen)
    assert seen["exporter"] is not None and vars(strategy)["_test_kspace_exporter"] is None
    vol = read_kspace_volume(tmp_path / "test" / "kspace_export" / "R8" / "f.h5")
    assert vol["pred"].shape == vol["target"].shape == (2, 8, 8, 3)
    assert vol["pred"].dtype == np.complex64 and vol["mask"].shape == (8, 8, 3)
    np.testing.assert_allclose(vol["target"] - vol["pred"], 1j, atol=1e-6)
    stamped = json.loads((tmp_path / "test_metrics.json").read_text())["kspace_export"]
    assert stamped == summary["kspace_export"]
    assert stamped["rungs"] == {"R8": ["f.h5"]} and stamped["target_mode"] == "rep_pair"
    assert stamped["coil_whitening_declared"] is True
    assert stamped["applied"] == {
        "R8": {"kspace_scale": "batch_kspace_scale", "log_decompressed": True, "unwhitened": True}
    }
    assert stamped["bytes_written"]["R8"] == 16 * 2 * 8 * 8 * 3 + 8 * 8 * 3


def _launch(config, strategy=None, *, sanity=False, validate_only=False):
    from spectramr.pipelines.test_pass import refuse_kspace_export_at_launch

    refuse_kspace_export_at_launch(
        config,
        strategy if strategy is not None else _ExportingStrategy(),
        is_sanity_check=sanity,
        validate_only=validate_only,
    )


class _Blocked(_Strategy):
    def kspace_export_blocker(self):
        return "model 'unet' is not a k-space cold-diffusion model"


def test_the_launch_refuses_every_run_whose_test_pass_would_not_export(monkeypatch):
    """Each case is a run that would otherwise train to the end and export nothing."""
    import pytest

    cases = [
        ({"sanity": True}, _export_config(export=True), None, "sanity-check"),
        ({}, _export_config(export=True, test_set=False), None, "no held-out test set"),
        ({}, _export_config(export=True, test_pass="infer"), None, "infer --test-split"),
        ({}, _export_config(export=True), _Blocked(), "not a k-space cold-diffusion"),
        ({}, _export_config(export=True), _Strategy(), "scores no k-space rungs"),
    ]
    for kw, config, strategy, match in cases:
        with pytest.raises(ValueError, match=match):
            _launch(config, strategy, **kw)
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(ValueError, match="nproc_per_node=1"):
        _launch(_export_config(export=True))


def test_the_launch_lets_a_servable_export_and_any_run_without_the_knob_through(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "1")
    _launch(_export_config(export=True))
    _launch(_export_config(export=True, test_pass="infer"), validate_only=True)
    _launch(_export_config(export=False, test_set=False), _Strategy(), sanity=True)
    _launch(_config(None), _Strategy())


def test_the_training_pipeline_refuses_before_its_first_step():
    """The launch check sits after the strategy is built and before the loop exists."""


    src = pipeline_source()
    call = src.index("refuse_kspace_export_at_launch(")
    assert call < src.index("TrainingLoop(") < src.index("loop.run(")
    assert src.index("strategy = factory.create_strategy(") < call
    sweep = src.index("refuse_sampler_sweep_at_launch(")
    assert src.index("strategy = factory.create_strategy(") < sweep < src.index("loop.run(")


def test_a_declared_sampler_sweep_runs_after_the_headline_pass_and_leaves_it_alone(tmp_path):
    import json

    from spectramr.infrastructure.training.sampler_sweep import swept_steps
    from spectramr.pipelines.test_pass import run_test_pass

    strategy = _Strategy()
    seen_steps = []
    writing = False

    class Loop:
        def evaluate(self, *, iteration, epoch, csv_file, split, publish_cascade=True):
            assert strategy.snapshot_session is None
            steps = swept_steps(strategy)
            # a sweep point renders no slice and stays out of the run's cascading CSV
            assert steps is None or strategy._test_slice_writer is None
            assert publish_cascade is (steps is None)
            if steps is not None and writing:  # the headline result is on disk first
                assert (tmp_path / "final_eval.json").exists()
            seen_steps.append(steps)
            psnr = 22.0 if steps is None else float(steps)
            _write(Path(csv_file).parent / "validation_batches.csv", [_row(0, psnr)])
            return {"val_psnr": psnr}

    config = SimpleNamespace(
        data=SimpleNamespace(source=SimpleNamespace(test_index_path="test.json")),
        validation=SimpleNamespace(
            export_kspace=False,
            sampling=SimpleNamespace(sweep=SimpleNamespace(axis="nfe", values=(4.0, 16.0))),
        ),
        run=SimpleNamespace(seed=1),
    )
    pipeline = type("P", (), {"data_loaders": {"test": object()}})()
    run_test_pass(
        Loop(), pipeline, strategy, config, tmp_path,
        iteration=5, weights="best", weights_iteration=3, write=False,
    )  # fmt: skip
    assert seen_steps == [None, 4, 16]  # headline first, unswept
    assert not (tmp_path / "final_eval.json").exists()  # write=False: a non-writing rank
    assert not (tmp_path / "sampler_sweep.json").exists()
    seen_steps.clear()
    writing = True
    run_test_pass(
        Loop(), pipeline, strategy, config, tmp_path,
        iteration=5, weights="best", weights_iteration=3,
    )  # fmt: skip
    assert seen_steps == [None, 4, 16]
    assert json.loads((tmp_path / "final_eval.json").read_text()) == {"psnr": {"s1/T1/f/0": 22.0}}
    sweep = json.loads((tmp_path / "sampler_sweep.json").read_text())
    assert [p["metrics"]["psnr"] for p in sweep["points"]] == [4.0, 16.0]
    assert [p["n_cases"] for p in sweep["points"]] == [1, 1]


def test_a_rerun_without_a_sweep_removes_the_older_sweep_file(tmp_path):
    from spectramr.pipelines.test_pass import run_test_pass

    stale = tmp_path / "sampler_sweep.json"
    stale.write_text("{}")
    pipeline = type("P", (), {"data_loaders": {"test": object()}})()
    run_test_pass(
        _Loop(_Strategy(), {}), pipeline, _Strategy(), _config(tmp_path), tmp_path,
        iteration=1, weights="final",
    )  # fmt: skip
    assert not stale.exists()


def test_a_failing_sweep_point_leaves_the_headline_result_on_disk(tmp_path):

    from spectramr.pipelines.test_pass import run_test_pass

    class Loop(_Loop):
        def evaluate(self, **kw):
            kw.pop("publish_cascade", None)
            return super().evaluate(**kw)  # reads no sweep point

    config = _config(tmp_path)
    config.validation = SimpleNamespace(
        export_kspace=False,
        sampling=SimpleNamespace(sweep=SimpleNamespace(axis="nfe", values=(4.0,))),
    )
    config.run = SimpleNamespace(seed=1)
    pipeline = type("P", (), {"data_loaders": {"test": object()}})()
    strategy = _Strategy()
    summary = run_test_pass(
        Loop(strategy, {}), pipeline, strategy, config, tmp_path, iteration=1, weights="w"
    )
    assert summary is not None and summary["split"] == "test"
    sweep = json.loads((tmp_path / "sampler_sweep.json").read_text())
    assert sweep["status"] == "failed" and sweep["points"] == []
    assert sweep["failure"]["value"] == 4.0 and "no validation sampler" in sweep["failure"]["error"]
    assert (tmp_path / "final_eval.json").exists()
    assert (tmp_path / "test_metrics.json").exists()
    assert strategy.snapshot_session is not None  # sinks restored after the failing point


def _provenance_config(val_target_mode):
    data = SimpleNamespace(
        target_mode="rep_pair",
        val_target_mode=val_target_mode,
        coils=SimpleNamespace(whitening=SimpleNamespace(enabled=False)),
    )
    return SimpleNamespace(data=data)


def test_the_export_provenance_names_the_pooled_reference_under_all_other_reps():
    from spectramr.pipelines.test_pass import _export_provenance

    pooled = _export_provenance(_provenance_config("all_other_reps"))["reference"]
    single = _export_provenance(_provenance_config("rep_pair"))["reference"]
    assert "target_alt" in pooled and "_tgt1/_tgt2" in pooled
    assert "target_alt" not in single


def test_a_blank_world_size_is_a_single_process_not_a_crash(monkeypatch) -> None:
    """``WORLD_SIZE=`` used to hit ``int("")``; the shared rule reads it as undeclared."""
    from spectramr.core.topology import resolve_world_size

    monkeypatch.setenv("WORLD_SIZE", "")
    assert resolve_world_size() == (1, "default")


def test_a_further_sink_named_by_the_caller_is_detached_and_restored() -> None:
    from types import SimpleNamespace

    from spectramr.pipelines.test_pass import report_sinks_detached

    probe = object()
    strategy = SimpleNamespace(_condition_probe=probe)
    with report_sinks_detached(strategy, "_condition_probe"):
        assert strategy._condition_probe is None
    assert strategy._condition_probe is probe
