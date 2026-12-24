"""ESPIRiT maps estimated on the drawn slices: whole batches equal the whole-volume path's, bit for bit."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io")

import spectramr.data.plane as plane
import spectramr.data.plane.project as P
from spectramr.data.plane import slice_maps
from spectramr.data.plane.datasets.universal import UniversalMRIDataset
from spectramr.data.plane.director_build import build_plane_train_loader
from tests.unit.data.plane.collation._same import assert_same
from tests.unit.data.plane.project.test_espirit_sensitivity import _kspace
from tests.unit.data.plane.test_director_build import _queue_config, _request, settings
from tests.unit.data.plane.test_loader_kwargs import _plan
from tests.utils import h5_fixture as h5fx

__all__ = ["settings"]

H, W, DEPTH, N = 24, 20, 6, 3
SPV, PASSES = 5, 2
COUNT = PASSES * N * SPV
FULL = (H, W, 1)


class _Halve(plane.Transform):
    """A declared stage after ESPIRiT that rewrites the maps."""

    def apply_transform(self, subject):
        subject["sensitivity_complex"].set_data(subject["sensitivity_complex"].data / 2)
        return subject


class _Pairs(plane.Transform):
    """Complex coils to re/im channel pairs, as ``ComplexToRealTransform`` leaves them."""

    def apply_transform(self, subject):
        k = subject["input"].data
        subject["input"].set_data(torch.view_as_real(k).movedim(-1, 1).flatten(0, 1).contiguous())
        return subject


@pytest.fixture
def index(tmp_path):
    records = []
    for v in range(N):
        k = torch.cat([_kspace(seed=10 * v + s) for s in range(DEPTH // 2)], -1)
        k[:, :, ::3] = 0  # undersampled, and one slice empty: its fraction is not the volume's
        k[..., v] = 0
        k[0, H // 2, W // 2, 5] = 2j  # only the imaginary half of a sample is non-zero
        path = tmp_path / f"sub{v}_T101.h5"
        with h5fx.File(path, "w") as f:
            f["kspace"] = k.permute(3, 0, 1, 2).numpy().astype(np.complex64)
        records.append({"primary_path": str(path), "file_id": f"sub{v}", "subject_id": f"sub{v}"})
    return records


def _dataset(index, *, before=(), after=(), **kwargs):
    stage = P.ESPIRiTSensitivityTransform(
        **{"acs_size": 12, "kernel_size": 4, "keys": ("input",), "loader_chain": "TRAIN", **kwargs}
    )
    chain = P.TracedCompose([*before, stage, *after, P._SyncSubjectAttributes()])
    return UniversalMRIDataset(index, transform=chain)


def _batches(dataset, patch, plan, workers=0):
    with plane.draw_scope("queue", seed=3):
        queue = plane.Queue(
            dataset, max_length=7, samples_per_volume=SPV, sampler=plane.UniformSampler(patch),
            num_workers=workers, start_background=False,
        )  # fmt: skip
        queue.slice_maps = plan
        patches = [queue[0] for _ in range(COUNT)]
        queue.close()
    return patches, [plane.SubjectsLoader._collate(patches[i : i + 2]) for i in range(0, COUNT, 2)]


def _compare(dataset, patch, plan, workers=0):
    (old, old_batches), (new, new_batches) = (
        _batches(dataset, patch, p, workers) for p in (None, plan)
    )
    for a, b in zip(new, old, strict=True):
        assert a.applied_transforms == b.applied_transforms
        assert set(a.__dict__) == set(b.__dict__)  # the attribute mirror's order is not served
        for name in b.get_images_names():
            assert type(a[name]) is type(b[name]) and np.array_equal(a[name].affine, b[name].affine)
    assert_same(new_batches, old_batches)
    return old


@pytest.fixture
def estimates(monkeypatch):
    """The depth of every k-space the late path estimates maps from."""
    depths, native = [], slice_maps.native

    class _Spy:
        def plane_stage_apply(self, stage, subject):
            depths.append(subject["input"].data.shape[-1])
            return native.plane_stage_apply(stage, subject)

    monkeypatch.setattr(slice_maps, "native", _Spy())
    return depths


@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("before", [(), (_Pairs(),)], ids=["complex", "pairs"])
def test_batches_equal_the_whole_volume_path_and_a_repeated_slice_is_estimated_once(
    index, estimates, before, workers
):
    dataset = _dataset(index, before=before)
    plan = slice_maps.plan_slice_maps(dataset, plane.UniformSampler(FULL))
    assert plan.provenance()["estimated_on"] == "drawn_slices"
    old = _compare(dataset, FULL, plan, workers)
    visits = {}
    for patch in old:
        visits.setdefault(patch["file_id"], []).append(int(patch["location"][2]))
    drawn = sum(
        len(set(s[i : i + SPV])) for s in visits.values() for i in range(0, PASSES * SPV, SPV)
    )
    assert drawn < len(old), "the draws hold no repeated slice"
    assert set(estimates) == {1}
    fractions = {float(p["espirit_acs_sampled_fraction"]) for p in old}
    assert min(fractions) > 0 and max(fractions) < 1


def test_the_callers_dataset_still_serves_whole_volume_maps(index):
    dataset = _dataset(index)
    members = list(dataset.transform.transforms)
    slice_maps.plan_slice_maps(dataset, plane.UniformSampler(FULL))
    assert dataset.transform.transforms == members
    assert dataset[0]["sensitivity_complex"].data.shape[-1] == DEPTH


@pytest.mark.parametrize(
    ("kwargs", "patch", "why"),
    [
        ({"after": (_Halve(),)}, FULL, "_Halve runs after the maps"),
        ({}, (H - 4, W, 1), "not the full plane"),
        ({}, (H, W, 2), "2 slices deep"),
        ({"loader_chain": "VAL"}, FULL, "caches whole-volume maps"),
    ],
)
def test_an_arm_that_needs_the_volume_keeps_todays_path(index, kwargs, patch, why):
    dataset = _dataset(index, **kwargs)
    plan = slice_maps.plan_slice_maps(dataset, plane.UniformSampler(patch))
    assert plan.stage is None and why in plan.reason
    assert plan.provenance()["estimated_on"] == "whole_volume"
    # The queue takes neither the view nor the patches' stage from such a plan.
    with plane.draw_scope("queue", seed=3):
        queue = plane.Queue(dataset, 7, SPV, plane.UniformSampler(patch), start_background=False)
        queue.slice_maps = plan
        assert queue._subject_loader(0).dataset is dataset
        queue.close()


def test_a_weighted_sampler_and_another_dataset_keep_todays_path(index):
    weighted = plane.WeightedSampler(FULL, "sensitivity")
    assert "WeightedSampler" in slice_maps.plan_slice_maps(_dataset(index), weighted).reason
    other = plane.SubjectsDataset([plane.Subject(input=plane.ScalarImage(tensor=_kspace()))])
    other.transform = _dataset(index).transform
    plan = slice_maps.plan_slice_maps(other, plane.UniformSampler(FULL))
    assert "SubjectsDataset is not" in plan.reason


def test_a_chain_without_espirit_has_no_plan(index):
    dataset = UniversalMRIDataset(index, transform=P.TracedCompose([P._SyncSubjectAttributes()]))
    assert slice_maps.plan_slice_maps(dataset, plane.UniformSampler(FULL)) is None


def test_the_stages_own_refusal_is_raised(index):
    dataset = _dataset(index, keys=("absent",))
    with pytest.raises(ValueError, match="found no k-space to calibrate from"):
        slice_maps.plan_slice_maps(dataset, plane.UniformSampler(FULL))
    dataset = _dataset(index, acs_size=3)
    plan = slice_maps.plan_slice_maps(dataset, plane.UniformSampler(FULL))
    with pytest.raises(ValueError, match="must be >= kernel_size"):
        _batches(dataset, FULL, plan)


def _stamp_another_fraction(monkeypatch):
    monkeypatch.setattr(slice_maps, "_sampled_fraction", lambda k, acs: torch.tensor(1.0))


def _swap_the_first_two_patches_maps(monkeypatch):
    real = slice_maps.SliceMaps.finish

    def finish(self, patches):
        a, b = real(self, patches)[:2]
        maps = a["sensitivity_complex"].data
        a["sensitivity_complex"].set_data(b["sensitivity_complex"].data)
        b["sensitivity_complex"].set_data(maps)
        return patches

    monkeypatch.setattr(slice_maps.SliceMaps, "finish", finish)


@pytest.mark.parametrize("plant", [_stamp_another_fraction, _swap_the_first_two_patches_maps])
def test_a_planted_defect_turns_the_comparison_red(index, monkeypatch, plant):
    dataset = _dataset(index)
    plant(monkeypatch)
    plan = slice_maps.plan_slice_maps(dataset, plane.UniformSampler(FULL))
    with pytest.raises(AssertionError, match=r"espirit_acs_sampled_fraction|sensitivity"):
        _compare(dataset, FULL, plan)


def test_the_train_loader_builds_the_plan_and_records_it(settings, index):
    config = replace(_queue_config(settings), patch_size=FULL)
    loader = build_plane_train_loader(
        "queue", _request(settings, _dataset(index), queue_config=config), plan=_plan(0, 0)
    )
    record = loader.dataset.provenance_counts()["espirit_maps"]
    assert record == {"estimated_on": "drawn_slices", "reason": "full-plane patches of depth 1"}
    assert loader.dataset.slice_maps.view is not None
