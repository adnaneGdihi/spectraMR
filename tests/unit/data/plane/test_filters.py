"""``Blur``/``RandomBlur`` and ``RescaleIntensity`` against the frozen ``data/volumes`` tapes."""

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

# The Gaussian weights use libm exp, numpy's SIMD exp can differ by an ulp per tap: the float32
# result is within one float32 ulp of scipy's, float64 within 1e-14 relative.
BLUR_F32_ULPS = 1
BLUR_F64_RTOL = 1e-14


def _ulps(a: torch.Tensor, b: torch.Tensor) -> int:
    ai, bi = a.contiguous().view(torch.int32).long(), b.contiguous().view(torch.int32).long()
    return int((ai - bi).abs().max())


@pytest.mark.parametrize("std", [(1.5, 0.7, 2.0), (0.0, 1.0, 0.0), (0, 0, 0), 3.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_blur_matches_scipy(std, dtype):
    x = torch.rand(2, 12, 10, 7, generator=torch.Generator().manual_seed(1)).to(dtype)
    affine = np.diag([0.8, 1.2, 2.0, 1.0])

    def run(t):
        s = t.Subject(image=t.ScalarImage(tensor=x, affine=affine))
        return t.transforms.Blur(std=std)(s)["image"].data if t is plane else blur_owner(s, std)

    got, want = run(plane), run(volumes)
    assert got.dtype == want.dtype
    if dtype == torch.float32:
        assert _ulps(got, want) <= BLUR_F32_ULPS
    else:
        torch.testing.assert_close(got, want, rtol=BLUR_F64_RTOL, atol=0)


def blur_owner(s, std):
    return volumes.noise.Blur(std=std)(s)["image"].data


def test_blur_of_integer_data_raises_by_name():
    s = plane.Subject(image=plane.ScalarImage(tensor=torch.ones(1, 4, 4, 4, dtype=torch.int16)))
    with pytest.raises(NotImplementedError, match="int16"):
        plane.transforms.Blur(std=1)(s)


def _random_blur(t):
    return t.RandomBlur()


def test_random_blur_twin_and_golden():
    got, want = replay_oracle(volumes, _random_blur)
    assert _ulps(got["image"].data, want["image"].data) <= BLUR_F32_ULPS
    assert torch.equal(got["label"].data, want["label"].data)
    assert matches_golden("transform:RandomBlur", [got["image"].data, got["label"].data])


def test_random_blur_repeats_leaves_labels_and_p0_is_identity():
    a, b = scoped(_random_blur), scoped(_random_blur)
    assert unchanged(a, b) and same_history(a.applied_transforms, b.applied_transforms)
    assert torch.equal(a["label"].data, subject(plane)["label"].data)
    assert unchanged(scoped(lambda t: t.RandomBlur(p=0)), subject(plane))


def test_random_blur_draw_distribution():
    t = plane.RandomBlur(std=(0.5, 2.5))
    v = np.array(over_samples(lambda s: t.get_params(t.std_ranges, s), 3000)).ravel()
    assert v.min() >= 0.5 and v.max() < 2.5
    assert abs(v.mean() - 1.5) < 0.03 and abs(v.std() - 2 / np.sqrt(12)) < 0.03


RESCALE = {
    "default": {},
    "percentiles": {"out_min_max": (0, 1), "percentiles": (1, 99)},
    "out-range": {"out_min_max": (-1, 3.5), "percentiles": (2.5, 97)},
    "in-range": {"in_min_max": (0.1, 0.9), "out_min_max": (-2, 2)},
    "masked": {"masking_method": "label", "percentiles": (5, 95)},
}


@pytest.mark.parametrize("name", sorted(RESCALE))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16])
def test_rescale_is_bitwise_the_owner(name, dtype):
    x = (torch.rand(1, 24, 20, 16, generator=torch.Generator().manual_seed(0)) * 500).to(dtype)

    def run(t):
        s = t.Subject(image=t.ScalarImage(tensor=x), label=t.LabelMap(tensor=(x > 250).float()))
        return t.RescaleIntensity(**RESCALE[name])(s)

    got, want = run(plane), run(volumes)
    for key in ("image", "label"):
        a, b = got[key].data, want[key].data
        assert a.dtype == b.dtype and torch.equal(a, b), key
    assert same_history(got.applied_transforms, want.applied_transforms)


def test_rescale_golden_and_warnings():
    out = plane.RescaleIntensity((0, 1), percentiles=(1, 99))(subject(plane))
    assert matches_golden("transform:RescaleIntensity", [out["image"].data, out["label"].data])
    flat = plane.Subject(image=plane.ScalarImage(tensor=torch.full((1, 3, 3, 3), 2.0)))
    with pytest.warns(RuntimeWarning, match="all the intensity values are the same"):
        assert torch.equal(plane.RescaleIntensity()(flat)["image"].data, flat["image"].data)
    empty = plane.Subject(
        image=plane.ScalarImage(tensor=torch.rand(1, 3, 3, 3)),
        mask=plane.LabelMap(tensor=torch.zeros(1, 3, 3, 3)),
    )
    with pytest.warns(RuntimeWarning, match="mask to compute the statistics is empty"):
        plane.RescaleIntensity(masking_method="mask")(empty)
    with pytest.raises(TypeError, match="float16"):
        half = plane.Subject(image=plane.ScalarImage(tensor=torch.rand(1, 3, 3, 3).half()))
        plane.RescaleIntensity()(half)
