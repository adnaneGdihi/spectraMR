"""A torch step inside a device chain: order, draw counters, and the host chain's batches."""

from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.core.seeding import SeedPlan
from spectramr.data.chain.chain_compose import _compose_copying_once
from spectramr.data.plane.compose import Compose
from spectramr.data.plane.device_placement import refused_stages
from spectramr.data.plane.device_steps import run_with_steps
from spectramr.data.plane.project import TargetScanner
from spectramr.pipelines.training.loop.device_feed import open_feed
from tests.unit.data.plane.test_device_chain import _Items, mounted, needs_chain, use_plan


class _Step(plane.Transform):
    def apply_transform(self, subject):
        return subject

    def apply_device_batch(self, batch, source):
        return {**batch, "seen": [*batch["seen"], (type(self).__name__, source)]}


class _Batch(dict):
    draws = None


def _ext(calls):
    def run_chain(chain, batch, *, key, on_stage):
        names = [type(t).__name__ for t in chain.transforms]
        calls.append((names, list(key.counters)))
        out = _Batch(batch, seen=[*batch["seen"], *names])
        out.draws = [k + len(names) for k in key.counters]
        return out

    def key(root, pass_index, samples, counters):
        return SimpleNamespace(samples=samples, counters=counters)

    return SimpleNamespace(run_chain=run_chain, PlaneKey=key, ChainBatch=_Batch)


def test_the_members_keep_their_order_and_the_counters_cross_the_step():
    calls, stages = [], []
    members = [plane.RandomFlip(), plane.RandomNoise(), _Step(), _Step(), plane.RandomGamma()]
    out = run_with_steps(
        _ext(calls),
        members,
        {"seen": []},
        cast(Any, "host"),
        (1, 0, ["a", "b"]),
        lambda n, _: stages.append(n),
    )
    assert calls == [(["RandomFlip", "RandomNoise"], [0, 0]), (["RandomGamma"], [2, 2])]
    step = ("_Step", "host")
    assert out["seen"] == ["RandomFlip", "RandomNoise", step, step, "RandomGamma"]
    assert out.draws == [3, 3] and stages == ["_Step", "_Step"]


@needs_chain
def test_a_step_is_placed_on_the_device_alone_and_not_inside_a_composite():
    assert refused_stages([plane.RandomFlip(), _Step()]) == []
    assert refused_stages([Compose([plane.RandomFlip(), _Step()])]) == ["Compose"]


@needs_chain
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_fed_batches_are_the_host_loaders():
    """Random stages on both sides of the step: their draws and the step's noise are the host's."""

    class _One(_Items):
        _plane_transform_last = True

        def __getitem__(self, i):
            keep, self.transform = self.transform, None
            subject = super().__getitem__(i)
            self.transform = keep
            for name in ("input", "target"):
                subject[name].set_data(subject[name].data[:1])
            return subject if keep is None else keep(subject)

    chain = _compose_copying_once([
        plane.RandomFlip(axes=(0, 1)),
        TargetScanner("hyperfine_rc8_axial", "keep", 5.0, ("T1",), 7, voxel_spacing_mm=(1.0, 0.9)),
        plane.RandomNoise(std=(0.01, 0.1), include=["input", "target"]),
    ])  # fmt: skip
    with use_plan(SeedPlan(master=3)):
        loader, placed = mounted(chain, _One(chain, shared=False))
        assert placed.on_device, placed.chain_device
        host = list(iter(loader))
        loader.set_epoch(0)
        fed = list(open_feed(loader, "cuda", 2, owner=loader))
    assert len(fed) == len(host) == 2 and loader.device_chain.stamp["host_batches"] == 0
    for a, b in zip(fed, host, strict=True):
        for key in ("input", "target", "kspace"):
            assert a[key].device.type == "cuda"
            torch.testing.assert_close(a[key].cpu(), b[key], rtol=1e-4, atol=1e-5)
