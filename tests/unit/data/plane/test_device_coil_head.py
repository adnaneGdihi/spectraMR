"""The dataset's coil head as the first device stage serves the batches of the host loader."""

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.core import snapshot_trace
from spectramr.core.seeding import SeedPlan
from spectramr.data.plane import device_chain, project
from spectramr.data.plane.device_batch import PARTS
from spectramr.data.plane.device_chain import served_batches
from spectramr.infrastructure.training.snapshot.loader_trace import trace_sample
from tests.unit.data.plane import test_device_chain as base
from tests.unit.data.plane._coil_heads import CASES, HAS_DEFER, C, fastmri, m4raw
from tests.unit.data.plane.test_device_chain import _no_probe_without_a_gpu, needs_chain, use_plan
from tests.unit.data.plane.test_device_queue import _fed, _full, needs_gpu

__all__ = ["_no_probe_without_a_gpu"]
needs_head = pytest.mark.skipif(not HAS_DEFER, reason="spectramr_io without deferred coil heads")


def gpu(test):
    return needs_head(needs_chain(pytest.mark.gpu(needs_gpu(test))))


def _chain():
    return base._compose_copying_once([
        plane.RandomFlip(axes=(0,), p=0.5, include=["input", "target"]),
        project.KSpaceNormalizationTransform(),
    ])  # fmt: skip


def _loader(name, tmp_path, *, queue=False, mount=True, workers=0):
    make, options = CASES[name]
    chain = _chain()
    dataset = make(tmp_path, chain, **options)
    if queue:
        dataset = plane.Queue(
            dataset, 7, 3, plane.UniformSampler((16, 12, 1)), num_workers=workers,
            start_background=False,
        )  # fmt: skip
        dataset.draw_role = "train"
    loader = base.loader_of(dataset, batch_size=2, pin_memory=torch.cuda.is_available())
    if mount:
        walk = base.steps(*chain.transforms)
        route = "queue" if queue else "full_slice"
        got = base.mount_chain(
            loader, chain, walk, base.placed(walk), role="train", device="cuda", route=route, ahead=2
        )  # fmt: skip
        assert got.on_device, got
    return loader


def _close(got, want):
    exact = not (want.is_floating_point() or want.is_complex())
    bound = 0 if exact else 2e-6 * float(want.abs().max())
    torch.testing.assert_close(got, want, rtol=0, atol=bound)


def _same(fed, want):
    assert len(fed) == len(want) > 0
    for f, w in zip(fed, want, strict=True):
        assert set(f) == set(w)
        for key, value in w.items():
            if isinstance(value, torch.Tensor):
                got = f[key].cpu()
                assert (got.dtype, got.shape) == (value.dtype, value.shape), key
                _close(got, value)
            else:
                assert f[key] == value, key


@needs_head
@needs_chain
def test_the_workers_serve_every_coil_and_the_stamp_names_the_device(tmp_path):
    """Fails while the item path combines: the raw batch has one coil then."""
    with use_plan(SeedPlan(master=3)):
        loader = _loader("fastmri rss", tmp_path)
        part = next(served_batches(loader))[PARTS][0]
        host = next(iter(loader))
    assert part["input"]["data"].shape[1] == C and part["input"]["data"].is_complex()
    assert host["input"].shape[1] < C
    assert loader.device_chain.stamp["coil_head"] == "cuda"
    first = type(loader.device_chain.chain.transforms[0])._plane_stage
    assert first == "CoilCombineTransform"


@needs_head
@needs_chain
def test_a_head_the_device_refuses_stays_in_the_workers_with_one_warning(
    tmp_path, monkeypatch, caplog
):
    def refuse(view):
        raise NotImplementedError("a coil-map store is checked against it")

    monkeypatch.setattr(device_chain, "without_coil_head", refuse)
    with use_plan(SeedPlan(master=3)):
        loader = _loader("fastmri rss", tmp_path)
        part = next(served_batches(loader))[PARTS][0]
    assert part["input"]["data"].shape[1] < C
    stamp = loader.device_chain.stamp
    assert stamp["chain_device"] == "cuda" and stamp["coil_head"].startswith("cpu (a coil-map")
    assert len([r for r in caplog.records if "coil head runs on the CPU" in r.getMessage()]) == 1


@gpu
@pytest.mark.parametrize("queue", [False, True])
@pytest.mark.parametrize("name", CASES)
def test_two_epochs_are_the_host_loaders(name, queue, tmp_path):
    if queue and "slices" in name:
        pytest.skip("a patch queue takes volumes")
    with use_plan(SeedPlan(master=3)):
        host = _loader(name, tmp_path, queue=queue, mount=False)
        want = [b for _ in range(2) for b in host]
        loader = _loader(name, tmp_path, queue=queue, workers=2)
        assert loader.device_chain.stamp["coil_head"] == "cuda"
        fed = _fed(loader, len(want))
    _same(fed, want)
    assert loader.device_chain.stamp["host_batches"] == 0


@gpu
@pytest.mark.parametrize("depth", [0, 2])
def test_a_queue_too_large_with_every_coil_is_combined_by_the_workers(
    tmp_path, monkeypatch, caplog, depth
):
    """The device holds the combined volumes and not the raw ones: the chain stays there."""
    from spectramr.data.plane.queue_bound import QueueBound

    kept, seen = QueueBound.misfit, []

    def small(self, *, volume, **rest):
        seen.append(volume)
        return "no room for every coil" if volume == max(seen) and len(seen) == 1 else kept(
            self, volume=volume, **rest
        )  # fmt: skip

    monkeypatch.setattr(QueueBound, "misfit", small)
    with use_plan(SeedPlan(master=3)):
        host = _loader("fastmri rss", tmp_path, queue=True, mount=False)
        want = [b for _ in range(3) for b in host]
        loader = _loader("fastmri rss", tmp_path, queue=True)
        fed = _fed(loader, len(want), depth)
    _same(fed, want)
    stamp = loader.device_chain.stamp
    assert stamp["chain_device"] == "cuda" and stamp["coil_head"] == "cpu (no room for every coil)"
    assert len(seen) == 2 and seen[1] < seen[0]
    assert len([r for r in caplog.records if "runs on the CPU" in r.getMessage()]) == 1


@gpu
def test_a_queue_with_no_room_at_all_ends_on_the_host_queue(tmp_path, monkeypatch):
    with use_plan(SeedPlan(master=3)):
        host = _loader("m4raw mean", tmp_path, queue=True, mount=False)
        want = [b for _ in range(3) for b in host]
        loader = _loader("m4raw mean", tmp_path, queue=True)
        _full(monkeypatch)
        fed = _fed(loader, len(want))
    _same(fed, want)
    stamp = loader.device_chain.stamp
    assert stamp["chain_device"].startswith("cpu (") and stamp["coil_head"] == "cpu"


@gpu
@pytest.mark.parametrize(("make", "name"), [
    (fastmri, "fastmri_coil_processing"), (m4raw, "m4raw_coil_processing")
])  # fmt: skip
def test_a_snapshot_shows_the_host_routes_dataset_stages(make, name, tmp_path):
    case = "fastmri rss" if make is fastmri else "m4raw mean"
    with use_plan(SeedPlan(master=3)):
        loader = _loader(case, tmp_path)
        seen = []
        for chain in (loader.device_chain.combined, loader.device_chain):
            with snapshot_trace.active(trace := snapshot_trace.SnapshotTrace("train", 5)):
                trace_sample(trace, loader.dataset, index=1, seed=5, device_chain=chain)
            seen.append([s for s in trace.stages if s.group == "loader"])
    host, device = seen
    assert [s.name for s in device] == [s.name for s in host]
    assert name in [s.name for s in device]
    for d, h in zip(device, host, strict=True):
        assert list(d.tensors) == list(h.tensors), d.name
        if d.name == name:
            assert d.params == h.params
        for key, t in h.tensors.items():
            got = d.tensors[key].cpu()
            assert got.shape == t.shape, (d.name, key)
            _close(got, t.cpu())
