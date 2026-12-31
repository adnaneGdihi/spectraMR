"""A loader build learns the extents its volume steps leave without running one fit."""

import numpy as np
import pytest
import torch
from spectramr_io import cleanup, spatial

from spectramr.data.chain.registry import build_transform
from spectramr.data.plane.dataset_views import shape_view
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.project.traced_compose import TracedCompose
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec import queue_guards
from tests.unit.data.plane.project import _series_route as route
from tests.utils import nifti_fixture as nii

HEAD = route.small_head() + 0.05


def _steps(path, size):
    at = route.affine()
    volume = np.pad(HEAD, [(0, max(n - m, 0)) for n, m in zip(size, HEAD.shape, strict=True)])
    nii.save(nii.Nifti1Image(volume[tuple(map(slice, size))], at), str(path))
    template = {"template": str(path), "iterations": [1]}
    return [
        {"name": "register_to_reference", "kwargs": {"kind": "translation"}},
        {"name": "brain_extraction", "kwargs": {}},
        {"name": "deface", "kwargs": {"apply_to": ["input", "target"], "mask": "brain_mask"}},
        {"name": "normalise_to_template",
         "kwargs": {**template, "apply_to": ["target", "brain_mask"]}},
    ]  # fmt: skip


@pytest.fixture
def calls(monkeypatch) -> list:
    """The fits that ran."""
    seen: list = []
    for module, name in (
        (spatial, "register"), (spatial, "brain_mask"), (spatial, "to_template"),
        (cleanup, "deface"),
    ):  # fmt: skip
        real = getattr(module, name)
        monkeypatch.setattr(
            module, name, lambda *a, _n=name, _f=real, **k: seen.append(_n) or _f(*a, **k)
        )
    return seen


def test_a_build_runs_no_fit_and_reads_the_extent_the_loader_serves(monkeypatch, tmp_path, calls):
    size = (36, 36, 30)  # not the scan's, so the extent can only come from the template
    route.write_pairs(tmp_path, 0.5 * HEAD, HEAD)
    seen = []
    decide = queue_guards._subject_fits
    monkeypatch.setattr(
        queue_guards, "_subject_fits", lambda s, p: seen.append((s, decide(s, p))) or seen[-1][1]
    )
    config = route.paired_settings(tmp_path, _steps(tmp_path / "t.nii", size))
    loaders = route.loaders(monkeypatch, config)
    assert not calls
    [(probed, fits)] = seen
    whole = next(iter(loaders["train"]))
    assert fits and {*calls} == {"register", "brain_mask", "to_template", "deface"}
    assert tuple(probed["input"].data.shape[-3:]) == size
    assert tuple(whole["input"].shape[-3:]) == route.SIZE  # the declared patch of it


class _Heads:
    """One pair behind ``transform``, without the padding a run's chain ends with."""

    def __init__(self, steps):
        members = [build_transform(s["name"], **s["kwargs"]) for s in steps]
        self.transform = TracedCompose(members)

    def __len__(self):
        return 1

    def __getitem__(self, i):
        held = {
            k: ScalarImage(tensor=torch.as_tensor(v)[None], affine=route.affine())
            for k, v in (("input", 0.5 * HEAD), ("target", HEAD))
        }
        return self.transform._plane_call_fresh(Subject(**held))


@pytest.mark.parametrize("size", [route.SIZE, (32, 36, 24)])
def test_the_patch_decision_is_that_of_the_whole_chain(tmp_path, calls, size):
    heads = _Heads(_steps(tmp_path / "t.nii", size))
    probed = queue_guards.filter_patch_compatible_subjects(
        heads, route.SIZE, probe=shape_view(heads)
    )
    assert not calls
    served = queue_guards.filter_patch_compatible_subjects(heads, route.SIZE)
    assert calls and len(probed) == len(served) == int(size == route.SIZE)


def test_the_build_still_refuses_a_scan_whose_position_is_unknown(monkeypatch, tmp_path):
    monkeypatch.setattr(route, "affine", lambda: np.eye(4))
    route.write_pairs(tmp_path, 0.5 * HEAD, HEAD)
    steps = [{"name": "deface", "kwargs": {}}]
    with pytest.raises(ValueError, match="identity affine"):
        route.loaders(monkeypatch, route.paired_settings(tmp_path, steps))
