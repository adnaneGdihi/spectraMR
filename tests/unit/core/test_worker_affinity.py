"""``data.loader.worker_affinity``: validation, no silent no-op, and the pin firing in a real worker."""

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import Dataset

import spectramr.core.worker_affinity as wa
from spectramr.config.schemas.data import DataLoaderConfigSchema
from spectramr.core.dataloader_workers import resolve_worker_options
from spectramr.data.plane.loader import SubjectsLoader

MAIN = Path(__file__).parents[3] / "src" / "spectramr" / "main.py"


class _Affinity(Dataset):
    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> torch.Tensor:
        return torch.tensor(sorted(os.sched_getaffinity(0)))


@pytest.fixture
def fake_io(monkeypatch):
    """An io extension whose ``gpu_local_cpus`` names one allowed CPU; the calls are recorded."""
    cpu = min(os.sched_getaffinity(0))
    calls = []

    def local_cpus(device):
        calls.append(device)
        return [cpu]

    monkeypatch.setattr(
        wa.native_extension, "extension_for", lambda *_: SimpleNamespace(gpu_local_cpus=local_cpus)
    )
    yield cpu, calls
    wa.arm_worker_affinity("none", None)


def test_schema_default_is_none_and_unknown_raises():
    assert DataLoaderConfigSchema().worker_affinity == "none"
    with pytest.raises(ValueError):
        DataLoaderConfigSchema.model_validate({"worker_affinity": "numa"})


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="worker_affinity"):
        wa.resolve_worker_affinity("numa", "cuda:0")


@pytest.mark.parametrize("device", [None, "cpu", torch.device("cpu")])
def test_gpu_local_without_an_accelerator_raises(device):
    with pytest.raises(RuntimeError, match="accelerator"):
        wa.resolve_worker_affinity("gpu_local", device)


def test_none_arms_nothing():
    assert wa.arm_worker_affinity("none", "cpu") == ()
    assert wa.active_worker_cpus() == ()
    assert resolve_worker_options("fork", 0.0).worker_affinity_cpus == ()


def test_gpu_local_asks_io_for_the_runs_device_and_reaches_the_options(fake_io):
    cpu, calls = fake_io
    assert wa.arm_worker_affinity("gpu_local", "cuda:1") == (cpu,)
    assert [d.index for d in calls] == [1]
    options = resolve_worker_options("fork", 0.0)
    assert options.as_dict()["worker_affinity_cpus"] == (cpu,)


def test_a_native_loader_thread_runs_on_the_pinned_cpus(fake_io):
    cpu, _ = fake_io
    wa.arm_worker_affinity("gpu_local", "cuda:0")
    mine = os.sched_getaffinity(0)
    loader = SubjectsLoader(_Affinity(), num_workers=1, collate_fn=lambda items: items[0])
    assert next(iter(loader)).tolist() == [cpu]
    assert os.sched_getaffinity(0) == mine  # the training thread keeps its cores


def test_a_pass_without_threads_is_not_pinned(fake_io):
    wa.arm_worker_affinity("gpu_local", "cuda:0")
    loader = SubjectsLoader(_Affinity(), num_workers=0, collate_fn=lambda items: items[0])
    assert next(iter(loader)).tolist() == sorted(os.sched_getaffinity(0))


def test_every_main_bootstrap_arms_it_after_the_accelerator():
    calls = [
        n
        for n in ast.walk(ast.parse(MAIN.read_text()))
        if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "arm_worker_affinity"
    ]
    assert len(calls) == 2  # training (experiment included) and inference
