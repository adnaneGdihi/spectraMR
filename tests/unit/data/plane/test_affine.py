"""``Affine`` and ``RandomAffine`` against the frozen ``data/volumes`` tapes (SimpleITK)."""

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

# The chain is composed in float64 here and from vnl-inverted transforms in ITK (allclose to
# about 1e-15): float32 output rounds the difference away, float64 output keeps it.
F64_RTOL = 1e-13
PARAMS = {"scales": (0.9, 1.1, 1.05), "degrees": (12, -7, 25), "translation": (1.5, -2, 0.5)}
BITWISE = {
    "minimum": {},
    "number": {"default_pad_value": 0.25, "default_pad_label": 1},
    "mean": {"default_pad_value": "mean"},
    "otsu": {"default_pad_value": "otsu"},
    "origin": {"center": "origin"},
    "bspline": {"image_interpolation": "bspline"},
    "nearest": {"image_interpolation": "nearest", "label_interpolation": "linear"},
}


@pytest.mark.parametrize("name", sorted(BITWISE))
def test_matches_the_owner_bitwise(name):
    def build(t):
        return t.Affine(**PARAMS, **BITWISE[name])

    want, got = build(volumes)(subject(volumes)), build(plane)(subject(plane))
    for key in ("image", "label"):
        a, b = got[key].data, want[key].data
        assert a.dtype == b.dtype and torch.equal(a, b), key
    assert same_history(got.applied_transforms, want.applied_transforms)


@pytest.mark.parametrize("dtype", [torch.float64, torch.int16])
@pytest.mark.parametrize("pad", ["minimum", "mean", "otsu"])
def test_dtypes_and_pad_rules(dtype, pad):
    g = torch.Generator().manual_seed(7)
    x = (torch.rand(2, 13, 11, 9, generator=g) * 300).to(dtype)

    def run(t):
        s = t.Subject(image=t.ScalarImage(tensor=x, affine=np.diag([1.2, 0.8, 1.5, 1.0])))
        return t.Affine(**PARAMS, default_pad_value=pad)(s)["image"].data

    got, want = run(plane), run(volumes)
    assert got.dtype == want.dtype
    if dtype == torch.float64:
        torch.testing.assert_close(got, want, rtol=F64_RTOL, atol=0)
    else:
        assert torch.equal(got, want)


def test_a_depth_one_image_rotates_in_plane_only():
    x = torch.rand(1, 16, 12, 1, generator=torch.Generator().manual_seed(2))

    def run(t):
        return t.Affine(**PARAMS)(t.Subject(image=t.ScalarImage(tensor=x)))["image"].data

    assert torch.equal(run(plane), run(volumes))


def test_the_inverse_is_allclose():
    # ITK inverts the inverted chain transform by transform; the plane composes it once.
    want = volumes.Affine(**PARAMS).inverse()(subject(volumes))
    got = plane.Affine(**PARAMS).inverse()(subject(plane))
    torch.testing.assert_close(got["image"].data, want["image"].data, rtol=0, atol=1e-5)
    differing = (got["label"].data != want["label"].data).float().mean()
    assert differing < 1e-3


def _random(t):
    return t.RandomAffine(scales=0.1, degrees=10, translation=2)


def test_twin_is_bitwise_and_meets_the_golden():
    got, want = replay_oracle(volumes, _random)
    assert unchanged(got, want)
    assert matches_golden("transform:RandomAffine", [got["image"].data, got["label"].data])


def test_random_repeats_records_its_twin_and_p0_is_identity():
    a, b = scoped(_random), scoped(_random)
    assert unchanged(a, b) and same_history(a.applied_transforms, b.applied_transforms)
    ((name, arguments),) = a.applied_transforms
    assert name == "Affine"
    replay = plane.Affine(**arguments)(subject(plane))
    assert unchanged(replay, a)
    assert unchanged(scoped(lambda t: t.RandomAffine(p=0)), subject(plane))
    iso = scoped(lambda t: t.RandomAffine(scales=(0.8, 1.2), isotropic=True))
    assert len(set(iso.applied_transforms[0][1]["scales"])) == 1


def test_draw_distribution():
    t = plane.RandomAffine(scales=(0.8, 1.2), degrees=(-10, 30), translation=(0, 4))
    draws = over_samples(lambda s: t.get_params(t.scales, t.degrees, t.translation, False, s), 3000)
    for i, (lo, hi) in enumerate([(0.8, 1.2), (-10, 30), (0, 4)]):
        v = np.array([d[i] for d in draws]).ravel()
        assert v.min() >= lo and v.max() < hi
        assert abs(v.mean() - (lo + hi) / 2) < 0.02 * (hi - lo)
        assert abs(v.std() - (hi - lo) / np.sqrt(12)) < 0.02 * (hi - lo)


@pytest.mark.parametrize("seed", range(12))
def test_border_pad_rules_over_varied_distributions(seed):
    g = torch.Generator().manual_seed(seed)
    shape = (1, 9 + seed % 4, 8 + seed % 3, 7)
    x = [torch.rand, torch.randn][seed % 2](shape, generator=g) ** (1 + seed % 3) * 10 ** (seed % 5)
    if seed % 4 == 3:
        x = x.round()

    def run(t, pad):
        s = t.Subject(image=t.ScalarImage(tensor=x.float()))
        return t.Affine(scales=1.3, degrees=20, translation=0, default_pad_value=pad)(s)

    for pad in ("mean", "otsu"):
        assert torch.equal(run(plane, pad)["image"].data, run(volumes, pad)["image"].data), pad
