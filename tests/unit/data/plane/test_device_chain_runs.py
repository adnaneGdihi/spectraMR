"""A mounted loader through a run: refused and bad batches, rank shares, resume, uneven batches."""

import logging
from dataclasses import replace

import pytest
import torch

import spectramr.data.plane as plane
from spectramr.core.native_extension import spectramr_io
from spectramr.core.seeding import SeedPlan
from spectramr.data.chain.chain_compose import _compose_copying_once
from spectramr.data.plane import device_checks, project
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.device_chain import DeviceChain, chain_on_device, host_batch
from spectramr.data.plane.device_host import host_batches
from spectramr.data.resumable_sampler import skip_consumed_batches
from spectramr.pipelines.training.loop.device_feed import open_feed
from tests.unit.data.plane.test_device_chain import _Items, _Unmarked, mounted, use_plan

GPU = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
    pytest.mark.skipif(
        not hasattr(spectramr_io._native, "ChainCursor"),
        reason="spectramr_io without device chains",
    ),
]


def gpu(test):
    for mark in GPU:
        test = mark(test)
    return test


@pytest.fixture(autouse=True)
def _clean():
    device_checks.discard()
    yield
    device_checks.discard()


class _Bad(_Items):
    """Item 5 is NaN."""

    _plane_transform_last = True

    def __getitem__(self, i):
        keep, self_transform = self.transform, None
        item = _Items(self_transform, self.order, self.n, self.shared)[i]
        if i == 5:
            item["input"].set_data(torch.full_like(item["input"].data, float("nan")))
        return item if keep is None else call_fresh(keep, item)


class _Later(_Items):
    """Items from 4 on differ from item 0: ``kind`` is their grid or their dtype."""

    _plane_transform_last = True
    kind = "grid"

    def __getitem__(self, i):
        item = _Items(None, self.order, self.n, self.shared)[i]
        if i >= 4 and self.kind == "grid":
            g = torch.Generator().manual_seed(100 + i)
            coarse = torch.rand(1, 12, 10, 1, generator=g)
            item.add_image(plane.ScalarImage(tensor=coarse), "coarse")
        elif i >= 4:
            item["kspace"].set_data((100 * item["kspace"].data).to(torch.int16))
        else:
            item.add_image(plane.ScalarImage(tensor=torch.ones(1, 24, 20, 1)), "coarse")
        return item if self.transform is None else call_fresh(self.transform, item)


class _Extents(_Items):
    """Volumes of unequal extent, as a validation batch of several subjects has."""

    _plane_transform_last = True

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        images = {
            k: plane.ScalarImage(tensor=torch.rand(2, 16 + 2 * (i % 3), 20, 4, generator=g))
            for k in ("input", "target")
        }
        item = plane.Subject(**images, file_id=f"f{i}", slice_index=i)
        return item if self.transform is None else call_fresh(self.transform, item)


def same(fed, want):
    assert len(fed) == len(want)
    for f, w in zip(fed, want, strict=True):
        assert set(f) == set(w)
        for key, value in w.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(f[key].cpu(), value, rtol=2e-6, atol=2e-6)
            else:
                assert f[key] == value, key


def both(loader, depth=2, epoch=0):
    loader.set_epoch(epoch)
    want = list(iter(loader))
    loader.set_epoch(epoch)
    return list(open_feed(loader, "cuda", depth, owner=loader)), want


def random_chain(*first):
    return _compose_copying_once(
        [*first, plane.RandomFlip(axes=(0, 1)), plane.RandomGamma(include=["input", "target"])]
    )


def test_a_refused_batch_is_the_host_chains_with_the_same_draws(monkeypatch, caplog):
    """On the CPU: only the refusal is staged; the batch, its key and its count are real."""
    monkeypatch.setattr(DeviceChain, "run_item", lambda *a: None)

    def refuse(self, moved, host, key, on_stage=None):
        raise NotImplementedError("Flip takes no complex64 image")

    monkeypatch.setattr(DeviceChain, "run", refuse)
    chain = random_chain()
    with use_plan(SeedPlan(master=3)), caplog.at_level(logging.WARNING):
        loader, got = mounted(chain, _Items(chain), shuffle=True, num_workers=2)
        assert got.on_device
        loader.device_chain = replace(loader.device_chain, device=torch.device("cpu"))
        loader.set_epoch(1)
        want = list(iter(loader))
        loader.set_epoch(1)
        fed = list(open_feed(loader, "cpu", 0, owner=loader))
    for f, w in zip(fed, want, strict=True):
        assert torch.equal(f["input"], w["input"]) and f["slice_index"] == w["slice_index"]
    stamp = loader.device_chain.stamp
    assert stamp["host_batches"] == 2 and "complex64" in stamp["host_batch_reason"]
    assert len(caplog.records) == 1 and "complex64" in caplog.text


def test_the_host_batch_of_a_key_is_the_loaders():
    chain = random_chain()
    with use_plan(SeedPlan(master=3)):
        loader = mounted(chain, _Unmarked(chain), shuffle=True)[0]
        loader.set_epoch(4)
        want = list(iter(loader))
        from spectramr.data.plane.draws import loader_seed

        keys = [(loader_seed("train"), 4, b) for b in loader._plane_batches]
        for key, w in zip(keys, want, strict=True):
            assert torch.equal(host_batch(loader, key)["input"], w["input"])


def test_a_loader_without_a_device_chain_is_its_own_host_view():
    chain = random_chain()
    with use_plan(SeedPlan(master=3)):
        loader = mounted(chain, _Unmarked(chain))[0]
    assert host_batches(loader) is loader


@gpu
@pytest.mark.parametrize("depth", [0, 2])
def test_a_nan_item_raises_on_the_runs_default_device(depth):
    chain = random_chain()
    with use_plan(SeedPlan(master=3)):
        loader, got = mounted(chain, _Bad(chain))
        assert got.on_device and loader.device_chain.device.index is not None
        with pytest.raises(ValueError, match=r"NaN or infinite.*'5'"):
            list(open_feed(loader, "cuda", depth, owner=loader))


@gpu
@pytest.mark.parametrize("kind", ["grid", "dtype"])
@pytest.mark.parametrize("depth", [0, 2])
def test_a_later_item_the_device_refuses_runs_on_the_host_with_the_same_draws(kind, depth, caplog):
    # The device warp takes no integer image with a mean padding.
    warp = plane.RandomAffine(default_pad_value="mean", include=["kspace"])
    chain = random_chain(project._ResampleToReferenceTransform(), warp)
    dataset = _Later(chain, n=12)
    dataset.kind = kind
    with use_plan(SeedPlan(master=3)), caplog.at_level(logging.WARNING):
        loader, got = mounted(chain, dataset, num_workers=2, pin_memory=True)
        assert got.on_device
        fed, want = both(loader, depth)
    assert all(f["input"].is_cuda for f in fed)
    same(fed, want)
    assert loader.device_chain.stamp["host_batches"] == 2
    assert loader.device_chain.stamp["chain_device"] == "cuda"
    assert sum("runs on the CPU for the batches" in r.getMessage() for r in caplog.records) == 1


@gpu
def test_a_bad_prefetched_batch_does_not_block_a_save_of_the_steps_before_it():
    chain = random_chain()
    with use_plan(SeedPlan(master=3)):
        loader, _ = mounted(chain, _Bad(chain))
        feed = open_feed(loader, "cuda", 2, owner=loader)
        next(feed)  # the batch of item 5 is on the device by now
        torch.cuda.synchronize()
        device_checks.settle(block=True)
        with pytest.raises(ValueError, match="'5'"):
            next(feed)
            device_checks.settle(block=True)


@gpu
def test_the_probe_leaves_no_check_behind():
    """The probe opens a gated stage's gate; what the stage then finds on item 0 is not the run's."""

    class Constant(_Items):
        _plane_transform_last = True

        def __getitem__(self, i):
            item = _Items(None, self.order, self.n, False)[i]
            if i == 0:
                item["input"].set_data(torch.ones_like(item["input"].data))
            return call_fresh(self.transform, item) if self.transform else item

    rare = plane.ZNormalization(include=["input"], p=1e-9)
    chain = _compose_copying_once([rare])
    with use_plan(SeedPlan(master=3)):
        loader, got = mounted(chain, Constant(chain))
        assert got.on_device and not device_checks._PENDING
        spectramr_io.gpu.check()
        fed, want = both(loader)
        device_checks.settle(block=True)
    same(fed, want)


@gpu
@pytest.mark.parametrize("drop_last", [False, True])
def test_the_last_partial_batch_is_the_hosts(drop_last):
    chain = random_chain()
    with use_plan(SeedPlan(master=3)):
        loader, _ = mounted(chain, _Items(chain, n=10), shuffle=True, drop_last=drop_last)
        fed, want = both(loader)
    same(fed, want)
    assert [len(f["file_id"]) for f in fed] == ([4, 4] if drop_last else [4, 4, 2])


@gpu
def test_a_mid_epoch_resume_serves_the_rest_of_the_pass():
    chain = random_chain()
    with use_plan(SeedPlan(master=3)):
        loader, _ = mounted(chain, _Items(chain, n=14), shuffle=True)
        whole = both(loader, epoch=2)[1]
        loader.set_epoch(2)
        skip_consumed_batches(loader, 2)
        same(list(open_feed(loader, "cuda", 2, owner=loader)), whole[2:])


@gpu
def test_a_ragged_validation_batch_is_padded_as_the_hosts():
    chain = _compose_copying_once([plane.RandomFlip(axes=(0, 1)), plane.RescaleIntensity((0, 1))])
    with use_plan(SeedPlan(master=3)):
        loader, got = mounted(chain, _Extents(chain, n=6))
        assert got.on_device
        fed, want = both(loader)
    assert "input_padding" in want[0]
    same(fed, want)


@gpu
def test_every_rank_share_keeps_the_device_chain_and_the_hosts_batches():
    chain = random_chain()
    with use_plan(SeedPlan(master=3)):
        loader, _ = mounted(chain, _Items(chain, n=16), shuffle=True)
        seen = []
        for rank in range(2):
            share = loader.sharded(rank, 2, pad=True)
            assert chain_on_device(share)
            fed, want = both(share, epoch=1)
            same(fed, want)
            seen += [i for f in fed for i in f["slice_index"]]
    assert sorted(seen) == list(range(16))


@gpu
def test_the_host_view_gives_the_device_chains_batches_in_host_memory():
    chain = random_chain()
    with use_plan(SeedPlan(master=3)):
        loader, _ = mounted(chain, _Items(chain), shuffle=True)
        view = host_batches(loader)
        assert len(view) == len(loader) and view.chain_stamp["chain_device"] == "cuda"
        fed, _ = both(loader)
        loader.set_epoch(0)
        kept = list(view)
    for f, k in zip(fed, kept, strict=True):
        assert not k["input"].is_cuda and torch.equal(k["input"], f["input"].cpu())
        assert set(k) == set(f)


@gpu
def test_the_host_view_raises_a_bad_batch_before_it_is_kept():
    chain = random_chain()
    with use_plan(SeedPlan(master=3)):
        loader, _ = mounted(chain, _Bad(chain))
        with pytest.raises(ValueError, match="'5'"):
            list(host_batches(loader))


@gpu
def test_calibration_and_the_sanity_batch_come_from_the_device_chain():
    from types import SimpleNamespace

    from spectramr.pipelines.training.calibration import _maybe_run_calibration
    from spectramr.pipelines.training.loop.prepare_run import build_data_iter

    chain = random_chain()
    with use_plan(SeedPlan(master=3)):
        loader, _ = mounted(chain, _Items(chain), shuffle=True)
        fed, _ = both(loader)
        loader.set_epoch(0)
        seen = []
        strategy = SimpleNamespace(run_calibration=lambda batches: seen.extend(batches) or {})
        _maybe_run_calibration(strategy, SimpleNamespace(data_loaders={"val": loader}), None, None)
        for f, s in zip(fed, seen, strict=True):
            assert not s["input"].is_cuda and torch.equal(s["input"], f["input"].cpu())

        loader.set_epoch(0)
        block = SimpleNamespace(loader=SimpleNamespace(device_prefetch=0))
        ctx = SimpleNamespace(
            config=SimpleNamespace(data=block, validation=block, training=None),
            pipeline=SimpleNamespace(device=torch.device("cuda")), is_sanity_check=True,
            logging_service=None, start_iteration=0, train_loader=loader, train_loader_len=2,
        )  # fmt: skip
        build_data_iter(ctx)
        for _ in range(2):  # the same batch each time, even when a step writes into it
            got = next(ctx.data_iter)
            assert got["input"].is_cuda and torch.equal(got["input"], fed[0]["input"])
            got["input"].zero_()
