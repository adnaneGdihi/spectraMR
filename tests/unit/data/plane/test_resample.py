"""``Resample``, ``Resize`` and ``RandomAnisotropy`` against the frozen goldens."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.unit.data.plane._cases import matches_golden, plane, subject
from tests.unit.data.plane._draws import over_samples, same_history, scoped, unchanged


def _image_subject(tio, tensor, affine=None, label=None):
    items = {"image": tio.ScalarImage(tensor=tensor, affine=affine)}
    if label is not None:
        items["label"] = tio.LabelMap(tensor=label, affine=affine)
    return tio.Subject(**items)


@pytest.mark.parametrize("name", ["Resample", "Resize"])
def test_golden(name):
    build = {"Resample": lambda t: t.Resample(1.5), "Resize": lambda t: t.Resize((12, 12, 8))}
    out = build[name](plane)(subject(plane))
    assert matches_golden(f"transform:{name}", [out["image"].data, out["label"].data])


def test_unported_options_raise_by_name():
    for name in ("lanczos", "gaussian", "welch"):
        with pytest.raises(NotImplementedError, match=name):
            plane.Resample(2, image_interpolation=name)(subject(plane))
    with pytest.raises(ValueError, match="Interpolation"):
        plane.Resample(2, image_interpolation="sinc")


def _anisotropy(t):
    return t.RandomAnisotropy()


def test_anisotropy_repeats_leaves_labels_and_p0_is_identity():
    a, b = scoped(_anisotropy), scoped(_anisotropy)
    assert unchanged(a, b) and same_history(a.applied_transforms, b.applied_transforms)
    assert [name for name, _ in a.applied_transforms] == ["Resample", "Resample"]
    assert torch.equal(a["label"].data, subject(plane)["label"].data)
    assert unchanged(scoped(lambda t: t.RandomAnisotropy(p=0)), subject(plane))


def test_anisotropy_draw_distribution():
    t = plane.RandomAnisotropy(axes=(0, 1, 2), downsampling=(1.5, 5))
    draws = over_samples(lambda s: t.get_params(t.axes, t.downsampling_range, s), 3000)
    axes = np.array([a for a, _ in draws])
    factors = np.array([d for _, d in draws])
    assert np.all(np.abs(np.bincount(axes, minlength=3) / len(axes) - 1 / 3) < 0.03)
    assert factors.min() >= 1.5 and factors.max() < 5
    assert abs(factors.mean() - 3.25) < 0.05 and abs(factors.std() - 3.5 / np.sqrt(12)) < 0.04
