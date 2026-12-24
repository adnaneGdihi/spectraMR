"""The deferred data checks: they go with their batch, and are read once it is handed over."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch

from spectramr.data.plane import device_checks


class _Event:
    def __init__(self):
        self.done = False

    def query(self):
        return self.done

    def synchronize(self):
        self.done = True


class _Status:
    def __init__(self, error=None):
        self.error = error

    def ready(self):
        return True

    def check(self):
        if self.error is not None:
            raise ValueError(self.error)


@pytest.fixture
def backend(monkeypatch):
    events, statuses = [], []

    def record_event(device):
        events.append(_Event())
        return events[-1]

    fake = SimpleNamespace(pins_host_memory=False, record_event=record_event)
    gpu = SimpleNamespace(take=lambda device: statuses.pop(0) if statuses else _Status())
    monkeypatch.setattr(device_checks, "backend_for", lambda device: fake)
    monkeypatch.setattr(device_checks, "extension_submodule", lambda *a: gpu)
    monkeypatch.setattr(device_checks, "_PENDING", deque())
    return SimpleNamespace(events=events, statuses=statuses)


CPU = torch.device("cpu")
GOOD = {"input": torch.ones(2)}
BAD = {
    "input": torch.tensor([1.0, float("nan")]),
    "target": torch.ones(2),
    "n": torch.ones(1).int(),
}


def _finished(batch, samples, **kwargs):
    checks = device_checks.check_batch(batch, samples, CPU, **kwargs)
    return device_checks.FinishedBatch(batch, checks)


def test_a_batch_no_chain_finished_owes_nothing(backend):
    assert device_checks.handed_over(GOOD) is GOOD
    device_checks.settle(block=True)


def test_a_nan_batch_is_raised_once_its_flags_arrive_and_not_before(backend):
    got = device_checks.handed_over(_finished(BAD, ["7", "8"]))
    assert type(got) is dict and got.keys() == BAD.keys()
    device_checks.settle()
    backend.events[0].done = True
    with pytest.raises(ValueError, match=r"\['input'\].*'7', '8'"):
        device_checks.settle()
    device_checks.settle()  # reported once


def test_block_waits_for_every_batch(backend):
    device_checks.handed_over(_finished(GOOD, ["0"]))
    device_checks.handed_over(_finished(BAD, ["1"]))
    with pytest.raises(ValueError, match="'1'"):
        device_checks.settle(block=True)


def test_a_prefetched_batch_is_no_ones_until_it_is_handed_over(backend):
    device_checks.handed_over(_finished(GOOD, ["0"]))
    ahead = _finished(BAD, ["1"])
    device_checks.settle(block=True)  # a checkpoint of the steps that ran
    device_checks.handed_over(ahead)
    with pytest.raises(ValueError, match="'1'"):
        device_checks.settle(block=True)


def test_validate_nans_off_still_reads_the_stages_status(backend):
    backend.statuses.append(_Status("ZNormalization: 1: constant"))
    device_checks.handed_over(_finished(BAD, ["1"], values=False))
    assert backend.events == []
    with pytest.raises(ValueError, match="constant"):
        device_checks.settle()


def test_an_ended_run_leaves_nothing_for_the_next(backend):
    device_checks.handed_over(_finished(BAD, ["1"]))
    device_checks.discard()
    device_checks.settle(block=True)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_runs_device_without_an_index_still_checks_its_tensors(monkeypatch):
    monkeypatch.setattr(device_checks, "take_status", lambda device: _Status())
    batch = {"input": BAD["input"].cuda()}
    with pytest.raises(ValueError, match="'input'"):
        device_checks.check_batch(batch, ["0"], torch.device("cuda")).read()
