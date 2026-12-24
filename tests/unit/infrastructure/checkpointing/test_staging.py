"""staging: pinned asynchronous snapshots, the pool bound, and the same-stream hazard."""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from spectramr.infrastructure.checkpointing import async_writer, codecs
from spectramr.infrastructure.checkpointing.async_writer import CheckpointWriter, snapshot_to_cpu
from spectramr.infrastructure.checkpointing.staging import (
    MAX_SNAPSHOTS,
    StagingError,
    StagingPool,
    _pinned_like,
)
from tests.unit.infrastructure.checkpointing.conftest import make_run_state

CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs a CUDA device for pinned staging"
)


class FakeEvent:
    synchronized = 0

    def synchronize(self) -> None:
        FakeEvent.synchronized += 1


def _cpu_pool() -> StagingPool:
    # CPU tensors stand in for CUDA ones so the pool logic runs everywhere.
    return StagingPool(
        ("cpu",), alloc=lambda t: torch.empty_like(t), event=lambda device: FakeEvent()
    )


def _path(tmp_path: Path, step: int) -> Path:
    tmp_path.joinpath("checkpoints").mkdir(exist_ok=True)
    return tmp_path / "checkpoints" / f"step_{step:08d}.pt"


def _tensors(obj, out=None):
    out = [] if out is None else out
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _tensors(v, out)
    elif isinstance(obj, list | tuple):
        for v in obj:
            _tensors(v, out)
    return out


def test_pool_refuses_a_third_snapshot_and_reuses_buffers() -> None:
    pool = _cpu_pool()
    a, b = pool.acquire(), pool.acquire()
    with pytest.raises(StagingError, match="in flight"):
        pool.acquire()
    assert pool.high_water == MAX_SNAPSHOTS
    a.release()
    again = pool.acquire()
    src = torch.arange(6.0).reshape(2, 3)
    first = again.stage(src)
    again.seal()
    again.release()
    second = pool.acquire()
    assert second is again and second.stage(src.clone()) is first
    b.release()


def test_a_buffer_the_next_snapshot_does_not_need_is_dropped() -> None:
    pool = _cpu_pool()
    slot = pool.acquire()
    slot.stage(torch.zeros(3))
    slot.stage(torch.zeros(3))
    slot.seal()
    slot.release()
    slot = pool.acquire()
    slot.stage(torch.zeros(3))
    slot.seal()
    assert len(slot._buffers[(torch.float32, (3,), (1,))]) == 1


def test_writer_stages_through_the_pool_and_returns_the_slot_after_a_failed_write(tmp_path) -> None:
    pool = _cpu_pool()
    writer = CheckpointWriter(staging=pool)
    FakeEvent.synchronized = 0
    with patch.object(async_writer.codecs, "write", side_effect=OSError("disk full")):
        writer.submit(_path(tmp_path, 1), make_run_state("pt"), None)
        with pytest.raises(RuntimeError, match="disk full"):
            writer.drain()
    assert len(pool._free) == MAX_SNAPSHOTS
    assert FakeEvent.synchronized == 1  # the writer thread waited on the event before writing
    writer.close(raise_fatal=False)


def test_writer_reuses_buffers_across_submits_and_keeps_the_state(tmp_path) -> None:
    pool = _cpu_pool()
    writer = CheckpointWriter(staging=pool)
    state = make_run_state("pt")
    writer.submit(_path(tmp_path, 1), state, None)
    writer.drain()
    ids = {id(b) for s in pool._free for v in s._buffers.values() for b in v}
    writer.submit(_path(tmp_path, 2), state, None)
    writer.drain()
    assert ids and ids == {id(b) for s in pool._free for v in s._buffers.values() for b in v}
    assert pool.high_water == 1
    got = codecs.read(_path(tmp_path, 2))
    want = snapshot_to_cpu(state)
    assert got["models"].keys() == want["models"].keys()
    for g, w in zip(_tensors(got["models"]), _tensors(want["models"]), strict=True):
        assert g.dtype == w.dtype and g.shape == w.shape and torch.equal(g, w)
    writer.close()


def test_a_snapshot_that_fails_to_stage_returns_its_slot() -> None:
    pool = _cpu_pool()
    writer = CheckpointWriter(staging=pool)
    with pytest.raises(TypeError, match="Cannot snapshot"):
        writer._stage({"x": torch.zeros(2), "bad": {1, torch.zeros(1)}})
    assert len(pool._free) == MAX_SNAPSHOTS


def test_pinned_allocation_failure_names_the_knob() -> None:
    with (
        patch("torch.empty_like", side_effect=RuntimeError("out of pinned memory")),
        pytest.raises(StagingError, match=r"checkpoint\.async_write"),
    ):
        _pinned_like(torch.zeros(2))


@CUDA
def test_cuda_the_file_holds_the_values_from_before_the_next_step(tmp_path) -> None:
    state = make_run_state("pt")
    for section in ("models", "ema", "optim"):
        state[section] = _to_cuda(state[section])
    live = [t for t in _tensors(state) if t.is_cuda and t.is_floating_point()]
    assert live
    want = snapshot_to_cpu(state)
    gate = threading.Event()
    real = codecs.write

    def write(path, st):
        assert gate.wait(timeout=10)
        real(path, st)

    writer = CheckpointWriter()
    big = torch.randn(1 << 20, device="cuda")  # keeps the stream busy ahead of the copies
    state["models"]["generator"]["big"] = big
    want["models"]["generator"]["big"] = big.cpu()
    with patch.object(async_writer.codecs, "write", write):
        writer.submit(_path(tmp_path, 1), state, None)
        for t in [*live, big]:  # the next optimizer step, enqueued on the same stream
            t.add_(1.0).mul_(3.0)
        gate.set()
        writer.drain()
    got = codecs.read(_path(tmp_path, 1))
    pairs = list(zip(_tensors(got), _tensors(want), strict=True))
    assert pairs and all(
        g.dtype == w.dtype and g.shape == w.shape and torch.equal(g, w) for g, w in pairs
    )
    assert not torch.equal(big.cpu(), want["models"]["generator"]["big"])  # the mutation did happen
    assert all(b.is_pinned() for s in writer._staging._free for v in s._buffers.values() for b in v)
    writer.close()


@CUDA
def test_cuda_buffers_return_to_the_pool_after_a_failed_write(tmp_path) -> None:
    state = {"meta": make_run_state("pt")["meta"], "w": torch.ones(4, device="cuda")}
    writer = CheckpointWriter()
    with patch.object(async_writer.codecs, "write", side_effect=OSError("disk full")):
        writer.submit(_path(tmp_path, 1), state, None)
        with pytest.raises(RuntimeError, match="disk full"):
            writer.drain()
    pool = writer._staging
    assert len(pool._free) == MAX_SNAPSHOTS and pool.high_water == 1
    writer.close(raise_fatal=False)


def _to_cuda(obj):
    if isinstance(obj, torch.Tensor):
        return obj.cuda()
    if isinstance(obj, dict):
        return type(obj)((k, _to_cuda(v)) for k, v in obj.items())
    if isinstance(obj, list):
        return [_to_cuda(v) for v in obj]
    return obj
