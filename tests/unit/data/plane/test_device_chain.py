"""Where a loader's chain runs, and that its device pass gives the host loader's batches."""

import logging
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import spectramr.data.plane as plane
from spectramr.config.schemas.collation import CollationConfigSchema
from spectramr.core import seeding
from spectramr.core.native_extension import spectramr_io
from spectramr.core.seeding import SeedPlan
from spectramr.data.chain.chain_compose import _compose_copying_once
from spectramr.data.chain.chain_plan import ChainStep
from spectramr.data.chain.stages import StagePlacement as P
from spectramr.data.plane import draws, project
from spectramr.data.plane.collation import create, guard_collate
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.device_chain import (
    PARTS,
    WORK,
    DeviceChain,
    chain_on_device,
    mount_chain,
    served_batches,
)
from spectramr.data.plane.device_placement import ChainPlacement, place_chain
from spectramr.data.plane.loader import SubjectsLoader
from spectramr.data.plane.loader_kwargs import with_draw_role
from spectramr.pipelines.training.loop.device_feed import open_feed

needs_chain = pytest.mark.skipif(
    not hasattr(spectramr_io._native, "ChainCursor"), reason="spectramr_io without device chains"
)
OPTIONS = {"squeeze_depth_dim": True}


@pytest.fixture(autouse=True)
def _no_probe_without_a_gpu(monkeypatch):
    if not torch.cuda.is_available():
        monkeypatch.setattr(DeviceChain, "run_item", lambda *a: None)


@contextmanager
def use_plan(plan):
    before = seeding.active_plan()
    seeding.install_plan(plan)
    try:
        yield
    finally:
        seeding.install_plan(before)


class _Loads(plane.Transform):
    """A metadata reader: a Python step that stays on the host."""

    def apply_transform(self, subject):
        subject["echo_time"] = 0.5
        return subject


class _Python(plane.Transform):
    def apply_transform(self, subject):
        return subject


class _Items(torch.utils.data.Dataset):
    _plane_transform_last = True

    def __init__(self, transform, order=("kspace", "input", "target"), n=8, shared=True):
        self.transform, self.order, self.n, self.shared = transform, order, n, shared

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        image = torch.rand(2, 24, 20, 1, generator=g)
        data = {"kspace": torch.randn(2, 24, 20, 1, generator=g), "input": image}
        data["target"] = image if self.shared else torch.rand(2, 24, 20, 1, generator=g)
        images = {k: plane.ScalarImage(tensor=data[k]) for k in self.order}
        subject = plane.Subject(**images, file_id=f"f{i}", slice_index=i, has_target=True)
        return subject if self.transform is None else call_fresh(self.transform, subject)


class _Unmarked(_Items):
    pass


def config(**collation):
    return SimpleNamespace(
        precision=SimpleNamespace(mode="single"),
        dataset_type="m4raw",
        collation=CollationConfigSchema(**collation),
        sampling=SimpleNamespace(patch_size=(24, 20, 1), enable_slab_mode=False),
    )


def steps(*members, readers=()):
    out = [ChainStep("metadata", P.METADATA, tuple(readers))] if readers else []
    return [*out, ChainStep("rest", P.GEOMETRY, tuple(members))]


def placed(walk, device="cuda", data=None):
    return place_chain(
        walk, "train", device=device, data_config=data or config(), patch=(24, 20, 1)
    )


def loader_of(dataset, **kwargs):
    collate = guard_collate(create("image", **OPTIONS).collate)
    return with_draw_role(SubjectsLoader(dataset, collate_fn=collate, **kwargs), "train")


def test_a_cpu_run_keeps_the_host_chain_silently_and_an_audit_says_it_has_no_device(caplog):
    walk = steps(plane.RandomFlip())
    with caplog.at_level(logging.WARNING):
        assert placed(walk, "cpu") == ChainPlacement("cpu", ("RandomFlip",))
        assert "no run device" in placed(walk, None).chain_device
    assert not caplog.records


@needs_chain
def test_the_metadata_readers_stay_on_the_host_and_the_rest_goes_to_the_device():
    got = placed(steps(plane.RandomFlip(), project._ValDebugStats(), readers=[_Loads()]))
    assert got.stamp() == {
        "chain_device": "cuda",
        "host_stages": ["_Loads"],
        "device_stages": ["RandomFlip", "_ValDebugStats"],
    }


@needs_chain
@pytest.mark.parametrize(
    ("walk", "data", "names"),
    [
        (steps(plane.OneOf([plane.RandomFlip(), _Python()])), None, "_Python"),
        (steps(plane.RandomFlip(), _Python()), None, "_Python"),
        (steps(plane.RandomFlip()), config(strategy="robust"), "robust"),
        (steps(plane.RandomFlip()), config(padding_mode="reflect"), "reflect"),
    ],
)
def test_a_chain_the_device_cannot_run_stays_whole_with_one_warning(walk, data, names, caplog):
    with caplog.at_level(logging.WARNING):
        got = placed(walk, data=data)
    assert got.chain_device.startswith("cpu (") and names in got.chain_device
    assert not got.device_stages and len(caplog.records) == 1
    assert names in caplog.records[0].getMessage()


def test_half_precision_keeps_the_host_chain():
    data = config()
    data.precision.mode = "half"
    assert "half" in placed(steps(plane.RandomFlip()), data=data).chain_device


def mounted(chain, dataset, route="full_slice", walk=None, **kwargs):
    loader = loader_of(dataset, batch_size=4, **kwargs)
    walk = walk or steps(*chain.transforms)
    ready = ChainPlacement("cuda", (), tuple(type(t).__name__ for t in chain.transforms))
    return loader, mount_chain(loader, chain, walk, ready, role="train", device="cuda", route=route)


def test_a_mounted_loader_serves_raw_batches_to_the_feed_and_host_batches_to_iter():
    chain = _compose_copying_once([plane.RandomFlip(axes=(0, 1))])
    with use_plan(SeedPlan(master=3)):
        loader, got = mounted(chain, _Items(chain), shuffle=True)
        assert got.on_device and chain_on_device(loader)
        loader.set_epoch(2)
        raw = next(served_batches(loader))
        loader.set_epoch(2)
        host = next(iter(loader))
        untouched = _Items(None)
        assert raw[PARTS][0]["file_id"] == host["file_id"]  # the same order and pass
        first = untouched[host["slice_index"][0]]
        assert torch.equal(raw[PARTS][0]["input"]["data"][0], first["input"].data)
        part = raw[PARTS][0]
        shared = part["input"]["data"].data_ptr() == part["target"]["data"].data_ptr()
        assert shared, "one buffer in, one buffer out: the shared GPU cases rely on it"
        root, pass_index, samples = raw[WORK].key
        assert (root, pass_index) == (draws.loader_seed("train"), 2)
        assert samples == host["slice_index"]


@pytest.mark.parametrize("subset", [False, True])
def test_the_dataset_keeps_its_chain_and_the_view_has_the_host_readers_only(subset):
    reader = _Loads()
    chain = _compose_copying_once([reader, plane.RandomFlip()])
    dataset = _Items(chain)
    served = torch.utils.data.Subset(dataset, [5, 2, 7, 1]) if subset else dataset
    with use_plan(SeedPlan(master=3)):
        walk = steps(chain.transforms[1], readers=[reader])
        loader, got = mounted(chain, served, walk=walk)
        assert got.on_device and dataset.transform is chain
        part = next(served_batches(loader))[PARTS][0]
    assert part["slice_index"] == ([5, 2, 7, 1] if subset else [0, 1, 2, 3])
    assert part["echo_time"] == [0.5] * 4


def test_a_dataset_without_a_device_pass_keeps_the_host_chain():
    chain = _compose_copying_once([plane.RandomFlip()])
    loader, got = mounted(chain, _Unmarked(chain))
    assert "_Unmarked" in got.chain_device and not chain_on_device(loader)


def test_a_resample_that_would_change_the_items_keeps_the_host_chain():
    class Uneven(_Items):
        _plane_transform_last = True

        def __getitem__(self, i):
            subject = super().__getitem__(i)
            subject.add_image(plane.ScalarImage(tensor=torch.rand(1, 12, 10, 1)), "coarse")
            return subject

    chain = _compose_copying_once([project._ResampleToReferenceTransform()])
    with use_plan(SeedPlan(master=3)):
        assert mounted(chain, _Items(chain))[1].on_device
        got = mounted(chain, Uneven(chain))[1]
    assert "_ResampleToReferenceTransform changes" in got.chain_device


def test_the_resample_hook_says_what_its_walk_does():
    keeps = project._ResampleToReferenceTransform()._plane_keeps
    near = np.diag([1.0, 1.5, 2.0, 1.0])
    far = near.copy()
    far[0, 3] = 1.0
    grid = ((2, 8, 8, 1), near)
    assert keeps({"kspace": grid}) and keeps({"kspace": grid, "input": grid})
    assert not keeps({"kspace": ((2, 9, 8, 1), near), "input": grid})
    assert not keeps({"kspace": ((2, 8, 8, 1), far), "input": grid})
    assert keeps({"kspace": ((2, 8, 8, 1), np.eye(4)), "input": grid})  # no position: by voxel


def test_a_device_pass_without_a_seed_root_is_refused():
    chain = _compose_copying_once([plane.RandomFlip()])
    with use_plan(SeedPlan(master=3)):
        loader, _ = mounted(chain, _Items(chain))
    with use_plan(None), pytest.raises(RuntimeError, match="SeedPlan"):
        served_batches(loader)


class _Double(_Items):
    _plane_transform_last = True

    def __getitem__(self, i):
        k = torch.randn(2, 24, 20, 1, dtype=torch.float64)
        subject = plane.Subject(kspace=plane.ScalarImage(tensor=k), slice_index=i)
        return subject if self.transform is None else call_fresh(self.transform, subject)


@needs_chain
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize(
    "stage",
    [
        plane.RandomAffine(p=1e-9),
        plane.OneOf({plane.RandomAffine(p=1e-9): 1}, p=1e-9),
    ],
)
def test_a_stage_that_takes_no_double_image_keeps_the_host_chain_however_rare_its_gate(stage):
    """Found by a real arm: the refusal came at the first batch whose gate opened."""
    chain = _compose_copying_once([stage])
    with use_plan(SeedPlan(master=3)):
        loader, got = mounted(chain, _Double(chain))
        assert mounted(chain, _Items(chain))[1].on_device
    assert "float64" in got.chain_device and not chain_on_device(loader)


CHAINS = {
    "random on both images": lambda: [
        plane.RandomFlip(axes=(0, 1)),
        plane.RandomNoise(std=(0.01, 0.1), include=["input", "target"]),
        plane.RandomGamma(include=["input", "target"]),
    ],
    "random blur and bias on both images": lambda: [
        plane.RandomBlur(std=(0.5, 2.0), include=["input", "target"]),
        plane.RandomBiasField(include=["input", "target"]),
    ],
    "gated and one of": lambda: [
        plane.RandomFlip(axes=(0,), p=0.5),
        plane.OneOf(
            {plane.RandomNoise(include=["input", "target"]): 1, plane.RandomGamma(): 1}, p=0.8
        ),
    ],
    "crop": lambda: [plane.CropOrPad((16, 28, 1))],
    "minimum size": lambda: [project._EnsureMinimumSpatialSize((32, 32, 1))],
}


@needs_chain
@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("depth", [0, 2])
@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("order", [("kspace", "input", "target"), ("target", "input", "kspace")])
@pytest.mark.parametrize("name", CHAINS)
def test_the_fed_batches_are_the_host_loaders(name, order, shared, depth):
    chain = _compose_copying_once(CHAINS[name]())
    dataset = _Items(chain, order=order, shared=shared)
    with use_plan(SeedPlan(master=3)):
        loader, got = mounted(chain, dataset, shuffle=True, pin_memory=True, num_workers=2)
        assert got.on_device
        want = list(iter(loader))
        loader.set_epoch(0)
        fed = list(open_feed(loader, "cuda", depth, owner=loader))
    assert len(fed) == len(want) == 2
    for w, f in zip(want, fed, strict=True):
        assert set(f) == set(w)
        for key, value in w.items():
            if isinstance(value, torch.Tensor):
                assert f[key].is_cuda
                torch.testing.assert_close(f[key].cpu(), value, rtol=2e-6, atol=2e-6)
            else:
                assert f[key] == value, key
