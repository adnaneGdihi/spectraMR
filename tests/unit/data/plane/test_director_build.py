"""The plane loaders of each route against the owner's loaders over the same subjects: the batch
keys, shapes and dtypes agree; the queue drops its last partial batch and pops on the calling
thread; what the plane cannot serve is refused by name."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("spectramr_io")

import spectramr.data.plane as plane
from spectramr.core import seeding
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.queue_config import TorchIOQueueConfig
from spectramr.data.builders.train_route import TrainLoaderRequest
from spectramr.data.plane.director_build import (
    build_plane_train_loader,
    build_plane_val_loader,
    plane_collate,
    refuse_unserved,
    wrap_served,
)
from spectramr.data.plane.shard import refuse_multi_domain_ranks
from spectramr.data.plane_spec.errors import PlaneRefused
from tests.unit.data.plane.test_loader_kwargs import _plan
from tests.unit.data.plane_spec._settings import make_settings

PATCH = (16, 16, 1)
N = 4


@pytest.fixture
def settings(monkeypatch):
    s = make_settings(
        data__collation={"strategy": "image"},
        data__sampling={"patch_size": list(PATCH), "samples_per_volume": 2, "queue_length": 8},
        data__loader={"batch_size": 3},
    )
    monkeypatch.setattr(seeding, "_ACTIVE", SeedPlan.for_data(s))
    return s


def _tensors():
    g = torch.Generator().manual_seed(0)
    return [
        (torch.rand(1, 16, 16, 1, generator=g), torch.rand(1, 16, 16, 1, generator=g))
        for _ in range(N)
    ]


def _dataset():
    subjects = [
        plane.Subject(
            input=plane.ScalarImage(tensor=x), target=plane.ScalarImage(tensor=y), file_id=f"f{i}"
        )
        for i, (x, y) in enumerate(_tensors())
    ]
    return plane.SubjectsDataset(subjects)


def _signature(batch):
    """Key -> (shape, dtype) of each tensor, nested dicts flattened by path; other values by type."""
    out = {}

    def walk(value, path):
        if isinstance(value, torch.Tensor):
            out[path] = (tuple(value.shape), value.dtype)
        elif isinstance(value, dict):
            for key, inner in value.items():
                walk(inner, f"{path}.{key}" if path else key)
        else:
            out[path] = type(value).__name__

    walk(batch, "")
    return out


def _queue_config(settings, workers=0):
    return TorchIOQueueConfig(
        queue_length=8,
        samples_per_volume=2,
        patch_size=PATCH,
        batch_size=3,
        num_workers=workers,
        pin_memory=False,
        persistent_workers=False,
        collation=settings.data.collation,
        dataset_type=settings.data.dataset_type,
        seed_plan=SeedPlan.for_data(settings),
    )


def _request(settings, dataset, *, queue_config=None, group=None, slice_sampler=None):
    return TrainLoaderRequest(
        config=settings,
        data_config=settings.data,
        dataset=dataset,
        loader_patch=PATCH,
        num_workers=0,
        pin_memory=False,
        persistent=False,
        prefetch=2,
        shuffle=True,
        group_sampler=group,
        slice_sampler=lambda: slice_sampler,
        queue_config=queue_config,
    )


def test_the_validation_batches_carry_the_items_in_order(settings):
    got = build_plane_val_loader(
        settings.data,
        _dataset(),
        plan=_plan(0, 2),
        batch_size=3,
        shuffle=False,
        loader_patch=PATCH,
    )
    assert got.num_workers == 2 and got.draw_role == "val"
    got_batches = list(got)
    assert [len(b["input"]) for b in got_batches] == [3, 1]
    want_x, want_y = (torch.stack(side) for side in zip(*_tensors(), strict=True))
    # the image collate squeezes the unit depth
    assert torch.equal(torch.cat([b["input"] for b in got_batches]), want_x.squeeze(-1))
    assert torch.equal(torch.cat([b["target"] for b in got_batches]), want_y.squeeze(-1))


@pytest.mark.parametrize("route", ["plain", "full_slice"])
def test_the_whole_item_routes_batch_the_items(settings, route):
    request = _request(settings, _dataset())
    got = build_plane_train_loader(route, request, plan=_plan(1, 0))
    assert got.num_workers == 1 and got.draw_role == "train"
    batch = next(iter(got))
    assert tuple(batch["input"].shape[:2]) == (3, 1)
    assert batch["input"].dtype == batch["target"].dtype == torch.float32


def test_the_queue_route_drops_the_last_partial_batch(settings):
    request = _request(settings, _dataset(), queue_config=_queue_config(settings, workers=2))
    got = build_plane_train_loader("queue", request, plan=_plan(2, 0))
    assert got.num_workers == 0 and got.dataset.num_workers == 2
    assert got.draw_role == got.dataset.draw_role == "train"
    assert got.drop_last
    got_batches = list(got)
    # 4 subjects x 2 patches = 8 patches: two batches of 3, the last 2 dropped.
    assert [len(b["input"]) for b in got_batches] == [3, 3]


def test_the_collate_keeps_the_strategy_reachable(settings):
    collate = plane_collate(settings.data, "val", PATCH)
    assert type(collate.__self__) is plane.collation.ImageCollateStrategy


def test_an_unknown_collate_strategy_is_refused(settings, monkeypatch):
    from spectramr.data.collation import strategy_selector

    monkeypatch.setattr(strategy_selector, "loader_collation", lambda *_a: ("mystery", {}))
    with pytest.raises(PlaneRefused) as err:
        plane_collate(settings.data, "val", PATCH)
    assert (err.value.area, err.value.kind) == ("collate", "mystery")


@pytest.mark.parametrize("route", ["plain", "full_slice", "queue"])
def test_a_volume_blocked_order_is_refused_on_every_route(settings, route):
    request = _request(
        settings,
        _dataset(),
        queue_config=_queue_config(settings),
        slice_sampler=object(),
    )
    with pytest.raises(PlaneRefused) as err:
        build_plane_train_loader(route, request, plan=_plan())
    assert (err.value.area, err.value.kind) == ("sampler", "volume_blocked")


def test_an_unknown_route_is_refused(settings):
    with pytest.raises(PlaneRefused) as err:
        build_plane_train_loader("stream", _request(settings, []), plan=_plan())
    assert (err.value.area, err.value.kind) == ("loader", "stream")


def test_only_a_multi_domain_order_is_refused_on_more_than_one_rank(monkeypatch):
    from spectramr.core import parallel_groups

    refuse_multi_domain_ranks()
    monkeypatch.setattr(parallel_groups, "dp_world_size", lambda: 2)
    refuse_unserved(make_settings().data, ())
    with pytest.raises(PlaneRefused) as err:
        refuse_multi_domain_ranks()
    assert (err.value.area, err.value.kind, err.value.option) == (
        "loader",
        "multi_domain_ranks",
        "world_size",
    )
    assert "parallel.num_devices: 1" in str(err.value)


def test_a_group_balanced_order_is_refused_from_the_config():
    grouped = make_settings(
        data__sampling__group_balanced=True, data__groups={"required_axes": ["site"]}
    )
    with pytest.raises(PlaneRefused) as err:
        refuse_unserved(grouped.data, ())
    assert (err.value.area, err.value.kind, err.value.option) == (
        "sampler",
        "group_balanced",
        "data.sampling.group_balanced",
    )
    assert "data.sampling.group_balanced: false" in str(err.value)


def test_a_patch_filter_drop_the_built_dataset_cannot_apply_is_refused(settings):
    class _Built(torch.utils.data.Dataset):
        """Items fixed at construction, as a plane dataset's; ``index`` is only metadata."""

        def __init__(self):
            self.index = [{"shape": [1, 1, 8, 8]}, {"shape": [1, 1, 16, 16]}]

        def __len__(self):
            return 2

    request = _request(settings, _Built(), queue_config=_queue_config(settings))
    with pytest.raises(PlaneRefused) as err:
        build_plane_train_loader("queue", request, plan=_plan())
    assert (err.value.area, err.value.kind) == ("patches", "patch_fit_filter")


def test_the_queue_patch_fit_loads_shapeless_subjects_inside_a_draw_scope(settings):
    """A dataset without per-record shapes is loaded through its transform by the patch-fit
    filter; a random stage there draws only inside a scope (the quantitative route's
    ``SimulateULFFromQMaps`` raised without one)."""
    from spectramr.data.plane import draws

    seen = []

    def drawing(subject):
        seen.append(draws.stream_seed("planted_random_stage", subject))
        return subject

    dataset = _dataset()
    dataset.set_transform(drawing)
    request = _request(settings, dataset, queue_config=_queue_config(settings))
    build_plane_train_loader("queue", request, plan=_plan())
    assert len(seen) >= N


@pytest.mark.parametrize(
    ("declared", "workers", "want"), [("auto", 2, 2), ("auto", 1, 4), (3, 2, 3), (3, 0, None)]
)
def test_the_queue_subject_loader_takes_the_owners_prefetch_and_the_stamp_records_it(
    settings, monkeypatch, declared, workers, want
):
    from dataclasses import replace

    from spectramr.data.plane import queue as queue_mod
    from spectramr.data.plane.loader_kwargs import applied_train_window

    built = []

    class _Recorded(plane.SubjectsLoader):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            built.append(self)

    monkeypatch.setattr(queue_mod, "SubjectsLoader", _Recorded)
    config = replace(_queue_config(settings, workers=workers), prefetch_factor=declared)
    request = _request(settings, _dataset(), queue_config=config)
    got = build_plane_train_loader("queue", request, plan=_plan(workers, 0))
    next(iter(got))
    assert got.dataset.subject_prefetch == want
    assert built and {loader.prefetch_factor for loader in built} == {want}
    assert applied_train_window(got) == {
        "prefetch_factor": want,
        "window": workers * (want or 1),
        "window_unit": "subject visits",
    }


def test_an_invalid_queue_prefetch_is_refused_by_the_owners_resolver(settings):
    config = _queue_config(settings, workers=2)
    object.__setattr__(config, "prefetch_factor", 0)
    request = _request(settings, _dataset(), queue_config=config)
    with pytest.raises(ValueError, match="prefetch_factor"):
        build_plane_train_loader("queue", request, plan=_plan(2, 0))


class _ItemPassSpy:
    """The native module, recording each ``plane_item_pass``: (dataset type, stock, collate
    given, visit given)."""

    def __init__(self, inner):
        self.inner, self.calls = inner, []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def plane_item_pass(self, dataset, stock, *rest, **kw):
        self.calls.append((type(dataset).__name__, stock, rest[-2] is not None, rest[-1] is not None))
        return self.inner.plane_item_pass(dataset, stock, *rest, **kw)


@pytest.mark.parametrize("route", ["val", "plain", "full_slice", "queue"])
def test_every_route_serves_its_items_on_the_rust_item_path(settings, monkeypatch, route):
    """A director route's pass is a ``plane_item_pass`` with the route's collate; the queue's
    subject loader is one too, with the visit."""
    from spectramr.data.plane import loader as loader_module

    spy = _ItemPassSpy(loader_module.native)
    monkeypatch.setattr(loader_module, "native", spy)
    dataset = _dataset()
    if route == "val":
        got = build_plane_val_loader(
            settings.data, dataset, plan=_plan(0, 2), batch_size=3, shuffle=False, loader_patch=PATCH
        )  # fmt: skip
    else:
        config = _queue_config(settings, workers=2) if route == "queue" else None
        got = build_plane_train_loader(
            route, _request(settings, dataset, queue_config=config), plan=_plan(2, 0)
        )
    assert list(got)
    outer = [c for c in spy.calls if c[0] == type(got.dataset).__name__]
    assert outer == [(type(got.dataset).__name__, route != "queue", True, False)]
    visits = [c for c in spy.calls if c[3]]
    assert visits == ([("SubjectsDataset", True, True, True)] if route == "queue" else [])


def test_the_served_wrappers_and_several_domains_pass_and_the_rest_are_refused_by_name():
    data = make_settings().data
    for wrappers in ((), ("meta_learning",), ("sfc_keys",), ("lazy_encode",)):
        refuse_unserved(data, wrappers)
    domains = [{"name": "a"}, {"name": "b"}]
    refuse_unserved(
        make_settings(data__multi_domain={"enabled": True, "domains": domains}).data, ()
    )
    for wrappers, want, fix in (
        (("unknown_wrapper",), ("wrapper", "unknown_wrapper", None), "the plane has no"),
        (("meta_learning", "sfc_keys"), ("wrapper", "sfc_keys", "meta_learning"), "data.expose"),
    ):
        with pytest.raises(PlaneRefused) as err:
            refuse_unserved(data, wrappers)
        assert (err.value.area, err.value.kind, err.value.option) == want
        assert fix in str(err.value)


def test_a_site_split_and_a_volume_ordered_plan_are_refused_with_the_yaml_fix():
    from types import SimpleNamespace

    from spectramr.data.plane.director_build import refuse_rewritten_data

    data = make_settings().data
    plan = SimpleNamespace(volume_ordered=False)
    refuse_rewritten_data(data, data, plan)
    with pytest.raises(PlaneRefused, match=r"data\.split\.test_sites") as err:
        refuse_rewritten_data(data, data.model_copy(), plan)
    assert (err.value.area, err.value.kind) == ("split", "sites")
    with pytest.raises(PlaneRefused, match="mrixfields") as err:
        refuse_rewritten_data(data, data, SimpleNamespace(volume_ordered=True))
    assert (err.value.area, err.value.kind) == ("sampler", "volume_blocked")


def test_wrap_served_wraps_each_built_split_only_when_an_expose_flag_is_set():
    from spectramr.data.plane.datasets.sfc_keys import SFCConformalFMRIKeysWrapper

    train, val = _dataset(), _dataset()
    physics = make_settings().physics
    assert wrap_served(train, val, {"expose_site_id": False}, physics) == (train, val)
    got_train, got_val = wrap_served(train, None, {"expose_site_id": True}, None)
    assert isinstance(got_train, SFCConformalFMRIKeysWrapper) and got_train.inner is train
    assert got_val is None
    assert int(got_train[0]["site_id"][0]) == 0  # no site label: the owner's 0


@pytest.mark.parametrize("fmt", ["npy", "h5", "nifti"])
def test_a_declared_infer_writer_is_served_and_an_unknown_writer_option_is_refused(fmt):
    from dataclasses import replace

    from spectramr.data.plane_spec.spec import build_plane_spec
    from spectramr.data.plane_spec.validate import validate_plane_spec

    declared = make_settings(data__modes__infer__output__format=fmt)
    refuse_unserved(declared.data, ())
    spec = build_plane_spec(declared)
    assert [w["kind"] for w in spec.writers] == [fmt]
    assert validate_plane_spec(spec) == spec.digest()

    (writer,) = spec.writers
    planted = {**writer, "options": {**writer["options"], "bogus": 1}}
    with pytest.raises(PlaneRefused, match="bogus") as err:
        validate_plane_spec(replace(spec, writers=(planted,)))
    assert (err.value.area, err.value.kind, err.value.option) == ("writer", fmt, "bogus")


def test_served_wrappers_name_lazy_encode():
    from spectramr.data.plane.director_build import SERVED_WRAPPERS

    assert set(SERVED_WRAPPERS) == {"meta_learning", "sfc_keys", "lazy_encode"}
