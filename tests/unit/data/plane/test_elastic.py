"""``ElasticDeformation`` and ``RandomElasticDeformation`` against the frozen ``data/volumes`` tapes (SimpleITK)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.unit.data.plane._cases import matches_golden, plane, subject
from tests.unit.data.plane._draws import (
    over_samples,
    replay_oracle,
    same_history,
    scoped,
    unchanged,
)
from tests.unit.data.plane._frozen_twin import twin

volumes = twin(__name__, "spectramr.data.volumes")


def _points(shape=(7, 6, 5), scale=2.0, seed=0):
    g = np.random.default_rng(seed)
    return (g.uniform(-scale, scale, (*shape, 3))).astype(np.float32)


CASES = {
    "linear": {},
    "bspline": {"image_interpolation": "bspline"},
    "nearest": {"image_interpolation": "nearest", "label_interpolation": "linear"},
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_the_owner_bitwise(name):
    def build(t):
        return t.ElasticDeformation(_points(), max_displacement=(2, 2, 2), **CASES[name])

    want, got = build(volumes)(subject(volumes)), build(plane)(subject(plane))
    for key in ("image", "label"):
        a, b = got[key].data, want[key].data
        assert a.dtype == b.dtype and torch.equal(a, b), key
    assert same_history(got.applied_transforms, want.applied_transforms)


@pytest.mark.parametrize("dtype", [torch.float64, torch.int16])
def test_dtypes_and_depth_one(dtype):
    for shape in [(2, 12, 10, 8), (1, 14, 11, 1)]:
        x = (torch.rand(shape, generator=torch.Generator().manual_seed(3)) * 90).to(dtype)

        def run(t, x=x):
            s = t.Subject(image=t.ScalarImage(tensor=x, affine=np.diag([0.9, 1.3, 2.0, 1.0])))
            return t.ElasticDeformation(_points(), max_displacement=(1, 1, 1))(s)["image"].data

        got, want = run(plane), run(volumes)
        assert got.dtype == want.dtype and torch.equal(got, want), shape


def test_inverse_negates_and_zero_displacement_is_identity():
    t = (
        volumes.ElasticDeformation(_points(), (2, 2, 2)),
        plane.ElasticDeformation(_points(), (2, 2, 2)),
    )
    want, got = t[0].inverse()(subject(volumes)), t[1].inverse()(subject(plane))
    assert torch.equal(got["image"].data, want["image"].data)
    same = plane.ElasticDeformation(_points(), max_displacement=(0, 0, 0))(subject(plane))
    assert unchanged(same, subject(plane))


def test_folding_warns_as_the_owner():
    with pytest.warns(RuntimeWarning, match="folding"):
        plane.ElasticDeformation(_points(), max_displacement=(50, 50, 50))(subject(plane))


def _random(t):
    return t.RandomElasticDeformation(max_displacement=2)


def test_twin_is_bitwise_and_meets_the_golden():
    got, want = replay_oracle(volumes, _random)
    assert unchanged(got, want)
    assert matches_golden(
        "transform:RandomElasticDeformation", [got["image"].data, got["label"].data]
    )


def test_random_repeats_and_p0_is_identity():
    a, b = scoped(_random), scoped(_random)
    assert unchanged(a, b) and same_history(a.applied_transforms, b.applied_transforms)
    assert [name for name, _ in a.applied_transforms] == ["ElasticDeformation"]
    assert unchanged(scoped(lambda t: t.RandomElasticDeformation(p=0)), subject(plane))


def test_coarse_field_distribution_and_locked_borders():
    t = plane.RandomElasticDeformation(num_control_points=(8, 7, 6), max_displacement=(2, 3, 4))
    fields = over_samples(
        lambda s: t.get_params(t.num_control_points, t.max_displacement, 2, s), 200
    )
    f = np.stack(fields)
    assert f.dtype == np.float32 and f.shape == (200, 8, 7, 6, 3)
    for border in (f[:, :2], f[:, -2:], f[:, :, :2], f[:, :, -2:]):
        assert not border.any()
    inner = f[:, 2:-2, 2:-2]
    for d, m in enumerate((2, 3, 4)):
        v = inner[..., d].ravel()
        assert v.min() >= -m and v.max() < m
        assert abs(v.mean()) < 0.02 * m and abs(v.std() - 2 * m / np.sqrt(12)) < 0.02 * m
