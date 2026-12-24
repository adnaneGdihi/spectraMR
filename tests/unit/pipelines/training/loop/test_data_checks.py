"""Every rank settles its data checks where every rank arrives, and all of them raise together."""

from types import SimpleNamespace

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp

from spectramr.data.plane import device_checks
from spectramr.pipelines.training.loop import checkpoint, data_checks


class _Owed:
    def __init__(self, error=None):
        self.error = error

    def ready(self):
        return True

    def read(self):
        if self.error:
            raise ValueError(self.error)


@pytest.fixture(autouse=True)
def _clean():
    device_checks.discard()
    yield
    device_checks.discard()


def _loop(**over):
    fields = dict.fromkeys(
        ("_checkpoint_manifest", "_checkpoint_signature", "checkpoint_service", "checkpoint_writer",
         "config", "early_stopping_service", "logging_service", "output_paths",
         "parallel_runtime", "pipeline", "strategy", "best_checkpoint_error", "diverged_at",
         "best_checkpoint_path")
    )  # fmt: skip
    fields |= {
        "checkpoint_enabled": True, "checkpoint_interval": 5, "epoch": 0, "last_saved_step": -1,
        "may_checkpoint": False, "train_loader_len": 10, "wall_clock_yield": False,
        "first_iteration": 0, "best_checkpoint_error_step": -1,
    }  # fmt: skip
    return SimpleNamespace(**fields | over)


def test_a_rank_that_writes_nothing_still_answers_for_its_batches():
    device_checks._PENDING.append(_Owed("rank 1's NaN"))
    checkpoint.save_periodic_checkpoint(_loop(), 4)  # not due: nothing is waited for
    with pytest.raises(ValueError, match="rank 1's NaN"):
        checkpoint.save_periodic_checkpoint(_loop(), 5)


@pytest.mark.parametrize("enabled", [True, False])
def test_the_last_batches_answer_at_the_end_with_or_without_a_checkpoint(enabled):
    device_checks._PENDING.append(_Owed("late NaN"))
    with pytest.raises(ValueError, match="late NaN"):
        checkpoint.save_final_checkpoint(_loop(checkpoint_enabled=enabled), 7)


def test_a_diverged_run_reports_the_divergence_first():
    device_checks._PENDING.append(_Owed("late NaN"))
    checkpoint.save_final_checkpoint(_loop(diverged_at=6), 7)


def _rank(rank, path, out):
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=2)
    try:
        device_checks._PENDING.append(_Owed("NaN in sample 5" if rank == 1 else None))
        try:
            data_checks.settle_on_every_rank()
            got = "passed"
        except ValueError as exc:
            got = str(exc)
        stamp = {"chain_device": "cuda", "host_batches": 0}
        if rank == 1:
            stamp |= {"host_batches": 3, "host_batch_reason": "complex64"}
        split = SimpleNamespace(plane={"chain": {"train": stamp, "val": {"chain_device": "cpu"}}})
        out[rank] = (got, data_checks.chain_record(SimpleNamespace(data_split=split)))
    finally:
        dist.destroy_process_group()


def test_one_ranks_bad_batch_stops_every_rank_and_the_counts_are_the_runs(tmp_path):
    with mp.get_context("spawn").Manager() as manager:
        out = manager.dict()
        mp.spawn(_rank, args=(tmp_path / "store", out), nprocs=2)
        texts = [out[r][0] for r in range(2)]
        records = [out[r][1] for r in range(2)]
    assert texts == ["rank 1: NaN in sample 5", "NaN in sample 5"]
    train = {"chain_device": "cuda", "host_batches": 3, "host_batch_reason": "complex64"}
    assert records == [{"train": train, "val": {"chain_device": "cpu"}}] * 2


def test_a_run_that_recorded_no_chain_reports_none():
    assert data_checks.chain_record(SimpleNamespace()) is None


@pytest.mark.parametrize("fails", [True, False])
def test_a_run_that_ends_or_fails_owes_the_next_one_nothing(fails, monkeypatch):
    from spectramr.pipelines.training.loop import runner

    def execute(*args, **kwargs):
        device_checks._PENDING.append(_Owed("this run's NaN"))
        if fails:
            raise RuntimeError("step failed")
        return {}

    monkeypatch.setattr(runner, "_execute_training_loop", execute)
    loop = runner.TrainingLoop(SimpleNamespace(), None, None, "m")
    if fails:
        with pytest.raises(RuntimeError, match="step failed"):
            loop.run()
    else:
        loop.run()
    device_checks.settle(block=True)
