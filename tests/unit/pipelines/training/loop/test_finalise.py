"""The loop closes by draining the background snapshot writes before reporting reads them."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from spectramr.pipelines.training.loop import finalise


def _ctx(strategy):
    monitor = SimpleNamespace(resolve=lambda: None)
    return SimpleNamespace(
        csv_sink=None,
        diverged_at=None,
        logging_service=None,
        losses_history=[],
        nonfinite_monitor=monitor,
        pipeline=SimpleNamespace(generator=None),
        strategy=strategy,
        final_loss=None,
    )


def test_drain_snapshots_drains_and_records_failures(caplog) -> None:
    drained: list[bool] = []
    session = SimpleNamespace(
        drain=lambda: drained.append(True), background=SimpleNamespace(failures=2)
    )
    ctx = _ctx(SimpleNamespace(snapshot_session=session))
    ctx.snapshot_write_failures = None
    with caplog.at_level("WARNING"):
        finalise.drain_snapshots(ctx)
    assert drained == [True] and ctx.snapshot_write_failures == 2
    assert "2 trace write(s) failed" in caplog.text


def test_close_loop_without_a_snapshot_session_is_a_no_op(monkeypatch) -> None:
    monkeypatch.setattr(finalise, "_final_loss_scalar", lambda losses: None)
    ctx = _ctx(SimpleNamespace(snapshot_session=None))
    finalise.close_loop(ctx, 10)
    assert ctx.diverged_at is None


def test_every_outcome_carries_the_run_wide_fields(monkeypatch) -> None:
    fields = SimpleNamespace(as_result_fields=lambda: {"val_passes": 3})
    wait = SimpleNamespace(as_result_fields=lambda: {"loader_wait_s": 1.5})
    monkeypatch.setattr(finalise, "_extract_es_best_iter", lambda svc: None)
    monkeypatch.setattr(finalise, "_evaluate_sanity_overfit", lambda *a: (True, {}))
    monkeypatch.setattr(finalise, "validation_failure_reason", lambda tally: None)

    def result(**over):
        ctx = SimpleNamespace(
            _loader_wait=wait, best_metrics={}, best_weights_restored=False, diverged_at=None,
            early_stopping_service=None, final_loss=0.1, is_sanity_check=False,
            logging_service=None, sanity_loss_trace=[], sanity_phase_trace=[], start_iteration=0,
            validation_tally=fields, wall_clock_yield=False, snapshot_write_failures=2,
            _feed_depths={"train": 2, "val": 0}, cpu_profile={"demand": {}},
            _chain_record={"train": {"chain_device": "cuda", "host_batches": 1}},
        )
        vars(ctx).update(over)
        return finalise.build_loop_result(ctx, 9)

    outcomes = [result(), result(diverged_at=4), result(is_sanity_check=True)]
    monkeypatch.setattr(finalise, "validation_failure_reason", lambda tally: "measured nothing")
    outcomes.append(result())
    for out in outcomes:
        assert out["val_passes"] == 3 and out["loader_wait_s"] == 1.5
        assert out["snapshot_write_failures"] == 2
        assert out["device_feed"] == {"train": 2, "val": 0}
        assert out["cpu_profile"] == {"demand": {}}
        assert out["transform_chain"]["train"]["host_batches"] == 1


@pytest.mark.parametrize(("sanity", "ended"), [(False, ["feed", "queue"]), (True, ["feed"])])
def test_the_end_of_a_run_closes_its_feed_and_its_patch_queue(sanity, ended) -> None:
    closed: list[str] = []
    queue = SimpleNamespace(_plane_pops_patches=True, close=lambda: closed.append("queue"))
    ctx = SimpleNamespace(
        data_iter=SimpleNamespace(close=lambda: closed.append("feed")),
        train_loader=SimpleNamespace(dataset=queue),
        is_sanity_check=sanity,
    )
    finalise.close_feed(ctx)
    assert closed == ended
