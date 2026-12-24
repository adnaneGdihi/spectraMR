"""The device patch queue serves the host queue's batches; what it cannot run stays on the host."""

import os
import threading

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.core.seeding import SeedPlan
from spectramr.data.plane import project
from spectramr.data.plane.device_chain import PARTS, WORK, served_batches
from spectramr.data.plane.device_patches import cut
from spectramr.data.plane.device_queue import DeviceQueue, queue_refusal
from spectramr.data.plane.loader import SubjectsLoader
from spectramr.data.plane_spec.queue_guards import KeptSubjects
from spectramr.data.resumable_sampler import skip_consumed_batches
from spectramr.pipelines.training.loop.device_feed import open_feed
from tests.unit.data.plane import test_device_chain as base
from tests.unit.data.plane.test_device_chain import _no_probe_without_a_gpu, needs_chain, use_plan

__all__ = ["_no_probe_without_a_gpu"]
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


class _Volumes(base._Items):
    """Volumes of 6 slices, so a patch of depth 1 has a corner on each axis."""

    _plane_transform_last = True

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        k = torch.randn(2, 24, 20, 6, generator=g) + 1j * torch.randn(2, 24, 20, 6, generator=g)
        x = torch.rand(1, 24, 20, 6, generator=g)
        affine = torch.eye(4)
        subject = plane.Subject(
            kspace=plane.ScalarImage(tensor=k, affine=affine),
            input=plane.ScalarImage(tensor=x, affine=affine),
            target=plane.ScalarImage(tensor=x, affine=affine),
            file_id=f"f{i}",
            scale=torch.tensor(float(i)),
        )
        return self.transform(subject) if self.transform is not None else subject

    def dry_iter(self):
        return [plane.Subject(t=plane.ScalarImage(tensor=torch.zeros(1, 1, 1, 1)))] * len(self)


class _Unequal(_Volumes):
    """Every volume has its own extent."""

    _plane_transform_last = True

    def __getitem__(self, i):
        subject = _Volumes(None, n=self.n)[i]
        for key in ("kspace", "input", "target"):
            subject[key].set_data(subject[key].data[:, : 24 - i, : 20 - 2 * i, : 6 - i % 3])
        return self.transform(subject) if self.transform is not None else subject


CHAINS = {
    "normalization": lambda: [project.KSpaceNormalizationTransform()],
    "random stages": lambda: [
        plane.RandomFlip(axes=(0,), p=0.5, include=["input", "target"]),
        plane.RandomGamma(include=["input", "target"]),
        plane.RandomNoise(include=["input"]),
    ],
}


def _loader(make, *, workers=2, max_length=7, spv=3, batch_size=2, kept=None, mount=True,
            volumes=_Volumes, ahead=2):  # fmt: skip
    chain = base._compose_copying_once(make())
    dataset = volumes(chain, n=5)
    if kept is not None:
        dataset = KeptSubjects(dataset, kept)
    queue = plane.Queue(
        dataset, max_length, spv, plane.UniformSampler((16, 12, 1)), num_workers=workers,
        start_background=False,
    )  # fmt: skip
    queue.draw_role = "train"
    collate = base.guard_collate(base.create("image", **base.OPTIONS).collate)
    loader = SubjectsLoader(
        queue, batch_size=batch_size, num_workers=0, collate_fn=collate, drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )  # fmt: skip
    loader.draw_role = "train"
    if mount:
        walk = base.steps(*chain.transforms)
        got = base.mount_chain(
            loader,
            chain,
            walk,
            base.placed(walk),
            role="train",
            device="cuda",
            route="queue",
            ahead=ahead,
        )
        assert got.on_device, got
    return loader


def _same(fed, want):
    assert len(fed) == len(want)
    for f, w in zip(fed, want, strict=True):
        assert set(f) == set(w)
        for key, value in w.items():
            if isinstance(value, torch.Tensor):
                assert f[key].is_cuda and f[key].dtype == value.dtype, key
                torch.testing.assert_close(f[key].cpu(), value, rtol=2e-6, atol=2e-6)
            else:
                assert f[key] == value, key


@needs_chain
@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("kept", [None, [0, 2, 3, 4]])
@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("workers", [0, 3])
@pytest.mark.parametrize("name", CHAINS)
def test_three_epochs_of_batches_are_the_host_queues(name, workers, depth, kept):
    with use_plan(SeedPlan(master=3)):
        host = _loader(CHAINS[name], workers=workers, kept=kept, mount=False)
        want = [b for _ in range(3) for b in host]
        loader = _loader(CHAINS[name], workers=workers, kept=kept)
        fed = [b for _ in range(3) for b in open_feed(loader, "cuda", depth, owner=loader)]
    _same(fed, want)
    visits = loader.dataset.device_visits
    left = {(v, k) for v, ks in visits.schedule._left.items() for k in ks}
    assert set(visits._held) <= left  # nothing cut stays once it was served


@needs_chain
@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("served", [1, 4, 7, 9])
def test_a_resume_continues_mid_queue(served):
    make = CHAINS["random stages"]
    with use_plan(SeedPlan(master=3)):
        host = _loader(make, mount=False)
        epoch = len(host)
        want = [b for _ in range(3) for b in host][served:]
        loader = _loader(make)
        assert skip_consumed_batches(loader, served % epoch, served_batches=served)
        fed = []
        while len(fed) < len(want):
            fed += list(open_feed(loader, "cuda", 2, owner=loader))
    _same(fed, want)


@needs_chain
@pytest.mark.gpu
@needs_gpu
def test_each_volume_runs_once_and_the_device_holds_only_waiting_patches(monkeypatch):
    runs, most = [], [0]
    kept = base.DeviceChain.transformed

    def spy(self, part, source, key, on_stage=None):
        runs.append((key[1], *key[2]))
        return kept(self, part, source, key, on_stage)

    with use_plan(SeedPlan(master=3)):
        loader = _loader(CHAINS["normalization"], max_length=6)
        monkeypatch.setattr(base.DeviceChain, "transformed", spy)
        visits = loader.dataset.device_visits
        for _ in range(4):
            for _ in open_feed(loader, "cuda", 2, owner=loader):
                most[0] = max(most[0], len(visits._held))
    assert len(runs) == len(set(runs)) >= 4 * 5 - 1
    assert 0 < most[0] <= visits.provenance()["max_patches_waiting"]


def _fed(loader, n, depth=2):
    out = []
    while len(out) < n:
        out += list(open_feed(loader, "cuda", depth, owner=loader))
    return out[:n]


def gpu(test):
    return needs_chain(pytest.mark.gpu(needs_gpu(test)))


def _full(monkeypatch):
    """A device with no memory left."""
    from spectramr.core.device_backend.cuda import CudaBackend

    monkeypatch.setattr(CudaBackend, "mem_get_info", lambda *a: (0, 0))
    monkeypatch.setattr(CudaBackend, "memory_reserved", lambda *a: 0)
    monkeypatch.setattr(CudaBackend, "memory_allocated", lambda *a: 0)


@gpu
@pytest.mark.parametrize("served", [0, 4])
@pytest.mark.parametrize("depth", [0, 2])
def test_a_queue_the_device_cannot_hold_is_served_by_the_host_queue(
    monkeypatch, caplog, depth, served
):
    make = CHAINS["random stages"]
    with use_plan(SeedPlan(master=3)):
        host = _loader(make, mount=False)
        want = [b for _ in range(3) for b in host][served:]
        loader = _loader(make)
        if served:
            assert skip_consumed_batches(loader, served % len(host), served_batches=served)
        _full(monkeypatch)
        fed = _fed(loader, len(want), depth)
    _same(fed, want)
    stamp = loader.device_chain.stamp
    assert stamp["chain_device"].startswith("cpu (its patch queue of queue_length 7")
    assert stamp["device_stages"] == [] and len(stamp["host_stages"]) == 3
    assert loader.device_chain.kind == "cpu"
    visits = loader.dataset.device_visits
    assert visits.provenance() is None and not visits._held and not visits._live
    [warned] = [r for r in caplog.records if "runs on the CPU" in r.getMessage()]
    assert "samples_per_volume" in warned.getMessage()


@gpu
def test_a_queue_that_leaves_the_device_before_it_starts_is_the_host_queue():
    """What a resume from a CPU checkpoint asks for; the resume point is set after it."""
    make = CHAINS["random stages"]
    with use_plan(SeedPlan(master=3)):
        host = _loader(make, mount=False)
        want = [b for _ in range(3) for b in host][5:]
        loader = _loader(make)
        loader.dataset.device_visits.leave_device("the checkpoint ran there")
        assert skip_consumed_batches(loader, 5 % len(host), served_batches=5)
        fed = _fed(loader, len(want))
    _same(fed, want)


@gpu
@pytest.mark.parametrize("batch_size", [1, 2])
def test_batches_with_a_volume_the_device_refuses_are_the_host_queues(monkeypatch, batch_size):
    """Only the refusal is staged: subjects 1 and 3 are refused in every pass."""
    make, runs = CHAINS["random stages"], []
    kept = base.DeviceChain.transformed

    def refuse(self, part, source, key, on_stage=None):
        if key[2][0] in (1, 3):
            runs.append(key)
            raise NotImplementedError("Flip takes no complex64 image")
        return kept(self, part, source, key, on_stage)

    with use_plan(SeedPlan(master=3)):
        host = _loader(make, batch_size=batch_size, mount=False)
        want = [b for _ in range(3) for b in host]
        loader = _loader(make, batch_size=batch_size)
        monkeypatch.setattr(base.DeviceChain, "transformed", refuse)
        fed = [b for _ in range(3) for b in open_feed(loader, "cuda", 2, owner=loader)]
    _same(fed, want)
    stamp, visits = loader.device_chain.stamp, loader.dataset.device_visits
    assert runs and 0 < stamp["host_batches"] < len(want)
    assert stamp["host_batch_reason"].startswith("Flip")
    waiting = set(visits.schedule._left)
    assert set(visits._made) <= waiting and set(visits._refused) <= waiting


@gpu
@pytest.mark.parametrize("name", CHAINS)
def test_volumes_of_unequal_extent_are_cut_as_the_host_queue_cuts_them(name):
    with use_plan(SeedPlan(master=3)):
        host = _loader(CHAINS[name], volumes=_Unequal, mount=False)
        want = [b for _ in range(3) for b in host]
        fed = _fed(_loader(CHAINS[name], volumes=_Unequal), len(want))
    _same(fed, want)


@gpu
def test_a_batch_larger_than_the_queue_spans_its_fills():
    opts = {"max_length": 4, "batch_size": 9}
    with use_plan(SeedPlan(master=3)):
        host = _loader(CHAINS["random stages"], **opts, mount=False)
        want = [b for _ in range(4) for b in host]
        fed = _fed(_loader(CHAINS["random stages"], **opts), len(want))
    _same(fed, want)


@gpu
def test_each_rank_is_fed_its_host_queues_share():
    with use_plan(SeedPlan(master=3)):
        for rank in range(2):
            host = _loader(CHAINS["random stages"], mount=False).sharded(rank, 2, pad=True)
            want = [b for _ in range(3) for b in host]
            loader = _loader(CHAINS["random stages"]).sharded(rank, 2, pad=True)
            assert len(loader) == len(host)
            _same(_fed(loader, len(want)), want)


@gpu
def test_batches_of_one_patch_share_no_tensor():
    with use_plan(SeedPlan(master=3)):
        fed = _fed(_loader(CHAINS["normalization"], batch_size=1), 15)
    for key in ("scale", "input"):
        assert len({b[key].untyped_storage().data_ptr() for b in fed}) == 15, key


@gpu
def test_no_pass_or_thread_is_left_over_many_epochs():
    with use_plan(SeedPlan(master=3)):
        loader, tasks = _loader(CHAINS["normalization"], workers=3), []
        for _ in range(12):
            for _ in open_feed(loader, "cuda", 2, owner=loader):
                pass
            tasks.append(len(os.listdir("/proc/self/task")))
            assert len(loader.dataset.device_visits._live) <= 1
        assert max(tasks[2:]) <= tasks[1] + 3  # one pass may load ahead
        loader.dataset.close()
        assert len(os.listdir("/proc/self/task")) <= tasks[0]
    assert not [t for t in threading.enumerate() if "prefetch" in t.name]


@gpu
def test_a_closed_feed_loses_only_what_it_had_popped():
    with use_plan(SeedPlan(master=3)):
        want = [b for _ in range(2) for b in _loader(CHAINS["random stages"], mount=False)]
        loader = _loader(CHAINS["random stages"])
        open_feed(loader, "cuda", 2, owner=loader).close()  # nothing was popped
        feed = open_feed(loader, "cuda", 0, owner=loader)
        fed = [next(feed) for _ in range(4)]
        feed.close()
        loader.dataset.close()
        assert not loader.dataset.device_visits._held
        fed += _fed(loader, 3)
    _same(fed, want[:7])


@gpu
def test_a_training_and_a_validation_feed_are_alive_together():
    with use_plan(SeedPlan(master=3)):
        want = list(_loader(CHAINS["random stages"], mount=False))
        train, val = (_loader(CHAINS["random stages"]) for _ in range(2))
        feed, got = open_feed(train, "cuda", 2, owner=train), []
        for batch in feed:
            got.append(batch)
            if len(got) == 2:
                _same(list(open_feed(val, "cuda", 2, owner=train, knob="validation")), want)
    _same(got, want)


@gpu
def test_an_error_in_the_chain_ends_the_feed_at_its_batch(monkeypatch):
    kept = base.DeviceChain.transformed
    runs = []

    def fail(self, *args):
        runs.append(args[2])
        if len(runs) == 4:
            raise ValueError("volume 4 is broken")
        return kept(self, *args)

    with use_plan(SeedPlan(master=3)):
        loader = _loader(CHAINS["normalization"], max_length=3, batch_size=3)
        monkeypatch.setattr(base.DeviceChain, "transformed", fail)
        feed, got = open_feed(loader, "cuda", 2, owner=loader), []
        with pytest.raises(ValueError, match="volume 4"):
            for batch in feed:
                got.append(batch)
    assert len(got) == 3 and len(runs) == 4


@needs_chain
def test_a_raw_batch_brings_each_volume_once_when_its_first_patch_is_served():
    with use_plan(SeedPlan(master=3)):
        loader = _loader(CHAINS["normalization"])
        seen = []
        for batch in served_batches(loader):
            work = batch[WORK]
            fresh = [visit for visit, _ in work.fresh]
            assert len(batch[PARTS]) == len(fresh) and len(work.patches) == 2
            assert [p["file_id"] for p in batch[PARTS]] == [[f"f{v.subject}"] for v in fresh]
            seen += fresh
            assert {p.visit for p in work.patches} <= set(seen)
        assert len(seen) == len(set(seen)) == 5


def test_without_a_seed_root_the_pass_is_refused():
    loader = _loader(CHAINS["normalization"], mount=False)
    with use_plan(None), pytest.raises(RuntimeError, match="no root"):
        next(DeviceQueue(loader.dataset, None, 2).batches(loader, [2]))


@pytest.mark.parametrize(
    ("sampler", "reason"),
    [
        (plane.UniformSampler(2), None),
        (plane.WeightedSampler(2, "pm"), "WeightedSampler patch sampler reads a voxel map"),
        (plane.LabelSampler(2, "seg"), "LabelSampler patch sampler reads a voxel map"),
    ],
)
def test_a_sampler_that_reads_voxels_stays_on_the_host(sampler, reason):
    queue = plane.Queue(_Volumes(None), 4, 2, sampler, start_background=False)
    got = queue_refusal(queue)
    assert got is None if reason is None else reason in got


def test_a_cut_shares_what_the_volume_shares_and_keeps_none_of_its_storage():
    x = torch.arange(2 * 6 * 5 * 4.0).reshape(1, 2, 6, 5, 4)
    volume = {
        "input": {"data": x, "affine": None, "type": ["intensity"]},
        "target": {"data": x, "affine": None, "type": ["intensity"]},
        "scale": x[0, 0, 0, 0, :1],
        "name": ["a"],
    }
    first, second = cut(volume, [[1, 0, 2], [0, 2, 3]], [3, 3, 1])
    assert torch.equal(first["input"], x[:, :, 1:4, 0:3, 2:3])
    assert torch.equal(second["target"], x[:, :, 0:3, 2:5, 3:4])
    assert first["input"] is first["target"] and first["input"] is not second["input"]
    assert first["name"] == ["a"]
    whole = x.untyped_storage().data_ptr()
    for t in (first["input"], first["scale"], second["input"]):
        assert t.untyped_storage().data_ptr() != whole
        assert t.untyped_storage().nbytes() == t.numel() * 4
