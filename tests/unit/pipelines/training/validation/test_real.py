"""``data.mixed.validate_real``: the second pass keeps its files and names apart."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from spectramr.infrastructure.training.condition_probe import ConditionProbe
from spectramr.pipelines.training.validation.condition_scores import publish_condition_scores
from spectramr.pipelines.training.validation.real import run_real_validation


def _calls(loaders, **kwargs):
    seen = []
    sink = SimpleNamespace(observed=True)
    strategy = SimpleNamespace(snapshot_session=sink)

    def run_pass(pipeline, strategy, iteration, epoch, logging_service, paths, **kw):
        seen.append((paths, kw, strategy.snapshot_session))
        return {"val_psnr": 2.0}

    pipeline = SimpleNamespace(data_loaders=loaders)
    out = run_real_validation(run_pass, pipeline, strategy, 4, 0, None, **kwargs)
    assert strategy.snapshot_session is sink
    return seen, out


def test_without_a_real_loader_nothing_runs():
    assert _calls({"val": object()}) == ([], {})
    assert _calls({"val_real": object()}, split="test") == ([], {})


def test_the_real_pass_writes_beside_the_run_and_names_its_metrics():
    seen, out = _calls(
        {"val_real": object()},
        output_paths={"run_output_dir": "/run"},
        csv_file="/run/logs/training_metrics.csv",
    )
    assert out == {"val_real_psnr": 2.0}
    ((paths, kw, snapshots),) = seen
    assert paths == {"run_output_dir": "/run/val_real"} and snapshots is None
    assert kw == {"csv_file": Path("/run/logs/val_real/training_metrics.csv"), "split": "val_real"}


def test_the_condition_probe_is_detached_so_no_held_out_row_is_written():
    """A measured batch has no condition_index, and the pass is not a held-out scanner's."""
    recorded = []
    controller: Any = SimpleNamespace(record_held_out=recorded.append, cells=[], reported=[])
    probe = ConditionProbe(controller)
    strategy = SimpleNamespace(_condition_probe=probe)

    def run_pass(pipeline, strategy, *args, **kw):
        assert strategy._condition_probe is None
        publish_condition_scores(strategy, SimpleNamespace(), kw["split"], {}, {}, {}, 2)
        return {}

    pipeline = SimpleNamespace(data_loaders={"val_real": object()})
    run_real_validation(run_pass, pipeline, strategy, 4, 0, None)
    assert strategy._condition_probe is probe and not recorded
