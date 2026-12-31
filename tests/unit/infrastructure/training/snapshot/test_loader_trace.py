"""The loader re-fetch records the sample's loader stages and advances no training RNG."""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from spectramr.core import snapshot_trace as st
import spectramr.data.plane as tio
from spectramr.data.plane.project.traced_compose import TracedCompose
from spectramr.infrastructure.training.snapshot.loader_trace import source_dataset, trace_sample

pytestmark = pytest.mark.unit


class _Noise(tio.Transform):
    """Draws from every RNG a real transform might use."""

    def __init__(self) -> None:
        super().__init__()
        self.gen = torch.Generator().manual_seed(7)
        self.np_rng = np.random.default_rng(3)

    def apply_transform(self, subject):
        n = (
            torch.rand(1, generator=self.gen)
            + torch.rand(1)
            + self.np_rng.random()
            + np.random.rand()
        )
        subject["input"].set_data(subject["input"].data + float(n) + random.random())
        return subject


class _Dataset:
    def __init__(self) -> None:
        self.transform = TracedCompose([_Noise()])

    def __len__(self) -> int:
        return 3

    def __getitem__(self, i: int):
        return self.transform(tio.Subject(input=tio.ScalarImage(tensor=torch.zeros(1, 4, 4, 1))))


def _draws(ds: _Dataset) -> tuple:
    noise = ds.transform.transforms[0]
    return (
        torch.rand(1).item(),
        np.random.rand(),
        random.random(),
        torch.rand(1, generator=noise.gen).item(),
        noise.np_rng.random(),
    )


def test_every_random_stream_continues_as_if_nothing_ran() -> None:
    ds_a, ds_b = _Dataset(), _Dataset()
    torch.manual_seed(0), np.random.seed(0), random.seed(0)
    expected = _draws(ds_a)

    torch.manual_seed(0), np.random.seed(0), random.seed(0)
    trace = st.SnapshotTrace(phase="train", step=5)
    with st.active(trace):
        trace_sample(trace, ds_b, index=4, seed=5)
    assert _draws(ds_b) == expected
    assert trace.batched is True, "the step's own stages are still sliced to sample 0"


def test_the_gpu_generators_are_not_reseeded(monkeypatch) -> None:
    """PLANTED: torch.manual_seed here set rank 0's GPU stream to the step number."""
    reseeded: list[int] = []
    monkeypatch.setattr(torch.cuda, "manual_seed_all", reseeded.append)
    with st.active(trace := st.SnapshotTrace(phase="train", step=5)):
        trace_sample(trace, _Dataset(), index=0, seed=5)
    assert reseeded == []


def test_the_loader_stages_land_in_the_trace_whole() -> None:
    trace = st.SnapshotTrace(phase="train", step=1)
    with st.active(trace):
        trace_sample(trace, _Dataset(), index=0, seed=1)
    assert [s.name for s in trace.stages] == ["dataset_output", "00__Noise"]
    assert trace.stages[1].tensors["input"].shape == (1, 4, 4)


def test_the_same_seed_reproduces_the_same_sample() -> None:
    outs = []
    for _ in range(2):
        trace = st.SnapshotTrace(phase="train", step=2)
        with st.active(trace):
            trace_sample(trace, _Dataset(), index=0, seed=2)
        outs.append(trace.stages[1].tensors["input"])
    assert torch.equal(*outs)


def test_a_patch_queue_is_traced_through_its_subjects_dataset() -> None:
    inner = _Dataset()
    assert source_dataset(SimpleNamespace(subjects_dataset=inner)) is inner
    assert source_dataset(inner) is inner


class _PlaneDataset:
    """Stands in for a plane dataset: it records the draw scope each fetch runs in."""

    def __init__(self) -> None:
        self.scopes: list = []

    def __len__(self) -> int:
        return 3

    def __getitem__(self, index: int):
        from spectramr.data.plane import draws

        self.scopes.append(draws._SCOPE.get())
        return {}


_PlaneDataset.__module__ = "spectramr.data.plane.datasets.fake"


@pytest.mark.parametrize("phase", ["train", "val"])
def test_a_plane_dataset_is_refetched_inside_a_draw_scope_seeded_from_the_step(phase) -> None:
    pytest.importorskip("spectramr_io")
    ds = _PlaneDataset()
    trace_sample(st.SnapshotTrace(phase=phase, step=4), ds, 1, seed=4)
    (scope,) = ds.scopes
    assert scope is not None and (scope.seed, scope.role) == (4, phase)


@pytest.mark.parametrize("on", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_a_device_chain_is_traced_stage_by_stage_on_the_item_the_view_serves(
    monkeypatch, on
) -> None:
    """The host prefix alone would show the item before every transform of the run."""

    class _Chain:
        view = _Dataset()
        coil_head = None
        device = torch.device(on)
        chain = SimpleNamespace(transforms=[])

        def stage_tensors(self, item, *, batched=False):
            return {k: item[k].data for k in ("input",)}

        def run_item(self, item, key, on_stage):
            self.key = key
            on_stage("Flip", tio.Subject(input=tio.ScalarImage(tensor=torch.ones(1, 4, 4, 1, device=on))))

    monkeypatch.setattr(_Dataset, "__module__", "spectramr.data.plane.datasets.fake")
    _Chain.view.transform = lambda subject: subject
    chain = _Chain()
    with st.active(trace := st.SnapshotTrace(phase="train", step=5)):
        trace_sample(trace, _Dataset(), index=4, seed=5, device_chain=chain)
    assert [s.name for s in trace.stages if s.group == "loader"] == ["dataset_output", "00_Flip"]
    for stage in trace.stages:
        if stage.settle is not None:
            stage.settle(stage)  # the writer thread's change test, against the host item
    assert trace.stages[-1].params["changed"] == ["input"]
    assert chain.key[2] == [4], "keyed by the traced sample, as its batch would be"
