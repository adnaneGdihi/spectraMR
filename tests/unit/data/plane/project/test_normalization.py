"""``ImageNormalizationTransform`` against ``data/transforms/normalization.py``: each strategy
on real and complex images, the ``compute_magnitude`` layout rules for real images, a zero-std
image, keys skipped, the source stamp and history.

Min-max and the percentile of ``|x|`` are bitwise. Where ``compute_magnitude`` pairs real
channels it calls torch's float32 CPU ``sqrt``, which is not correctly rounded (bits 1059425356
give 1062067552 against IEEE's 1062067553); the plane's IEEE ``sqrt`` can then move an
interpolated quantile by one ulp, so those layouts agree within 1e-6. Z-score: within 8 eps."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.normalization.image_spec import ImageNormalizationSpec
from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec
from spectramr.data.normalization.strategy import NormalizationConfig, NormalizationStrategy
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.normalization")

S = NormalizationStrategy


def _spec(strategy, **kw):
    return ImageNormalizationSpec(
        config=NormalizationConfig(strategy=strategy, **kw), source="test"
    )


def _entries(shape=(1, 8, 6, 1), complex_input=False, constant=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(*shape, generator=g) * 5 + 0.5
    if constant:
        x = torch.full(shape, 3.0)
    inp = torch.complex(x, torch.randn(*shape, generator=g)) if complex_input else x
    return {
        "input": ("scalar", inp),
        "target": ("scalar", torch.rand(*shape, generator=g) * 2),
        "kspace": ("scalar", torch.randn(2, 8, 6, 1, generator=g)),
        "Image": ("scalar", torch.rand(*shape, generator=g)),
        "mask": ("label", torch.ones(1, 8, 6, 1)),
    }


def _run(spec, entries, atol=None):
    want = owner.ImageNormalizationTransform(spec)(build(owner_tio, entries))
    got = P.ImageNormalizationTransform(spec)(build(T, entries))
    assert_same(want, got, atol=atol)
    return got


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"percentile": 0.5},
        {"clamp": False},
        {"out_range": (-1.0, 1.0)},
        {"out_range": (-1.0, 1.0), "clamp": False},
        {"min_scale": 10.0},
    ],
)
@pytest.mark.parametrize(
    "shape", [(1, 8, 6, 1), (4, 8, 6, 1), (2, 8, 6, 1), (3, 2, 6, 1), (3, 8, 6, 2)]
)
def test_percentile_is_the_owners_including_its_layout_rules(kw, shape):
    paired = shape[0] % 2 == 0 or shape[1] == 2
    atol = dict.fromkeys(("input", "target", "Image"), 1e-6) if paired else None
    _run(_spec(S.PERCENTILE, **kw), _entries(shape=shape), atol=atol)


def test_percentile_divides_complex_images_as_the_owner():
    _run(_spec(S.PERCENTILE, clamp=False), _entries(complex_input=True))


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("constant", [False, True])
def test_zscore_is_the_owners_within_eight_eps(complex_input, constant):
    entries = _entries(complex_input=complex_input, constant=constant)
    atol = dict.fromkeys(("input", "target", "Image"), 8 * torch.finfo(torch.float32).eps * 4)
    got = _run(_spec(S.ZSCORE), entries, atol=atol)
    if constant and not complex_input:  # a constant real image: std 0, so zeros (add_eps)
        assert torch.equal(got["input"].data, torch.zeros_like(got["input"].data))


@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("constant", [False, True])
@pytest.mark.parametrize("out_range", [(0.0, 1.0), (-2.0, 3.0)])
def test_minmax_is_bitwise_the_owners(complex_input, constant, out_range):
    _run(
        _spec(S.MINMAX, out_range=out_range),
        _entries(complex_input=complex_input, constant=constant),
    )


@pytest.mark.parametrize("strategy", [S.PERCENTILE, S.ZSCORE, S.MINMAX])
@pytest.mark.parametrize("complex_input", [False, True])
def test_float64_images_are_the_owners(strategy, complex_input):
    entries = {k: (kind, x.to(torch.complex128 if x.is_complex() else torch.float64))
               for k, (kind, x) in _entries(complex_input=complex_input).items()}  # fmt: skip
    kw = {"clamp": False} if strategy == S.PERCENTILE else {}
    # torch's complex128 ``abs`` is not IEEE ``hypot`` on every input (one ulp here).
    loose = strategy == S.ZSCORE or complex_input
    atol = dict.fromkeys(("input", "target", "Image"), 1e-12) if loose else None
    _run(_spec(strategy, **kw), entries, atol=atol)


def test_a_complex_image_under_the_default_clamp_raises_as_the_owner():
    entries = _entries(complex_input=True)
    with pytest.raises(NotImplementedError) as want:
        owner.ImageNormalizationTransform(_spec(S.PERCENTILE))(build(owner_tio, entries))
    with pytest.raises(NotImplementedError) as got:
        P.ImageNormalizationTransform(_spec(S.PERCENTILE))(build(T, entries))
    assert str(got.value) == str(want.value)


def test_none_writes_nothing_not_even_the_stamp():
    got = _run(_spec(S.NONE), _entries())
    assert "image_normalization_source" not in got


def test_the_owners_behaviours_are_named_on_the_class():
    assert P.ImageNormalizationTransform._zero_std == "add_eps"
    assert P.ImageNormalizationTransform._magnitude == "owner_layouts"
    assert P.ImageNormalizationTransform.IMAGE_KEYS == owner.ImageNormalizationTransform.IMAGE_KEYS


def test_kspace_normalization_checks_its_options_once_in_the_owner_spec():
    t = P.KSpaceNormalizationTransform(scale_domain="image")
    assert isinstance(t.spec, KSpaceNormalizationSpec)
    assert not hasattr(t, "scale_domain")
    with pytest.raises(ValueError, match=r"Unknown scale_domain='fourier'"):
        P.KSpaceNormalizationTransform(scale_domain="fourier")


def test_kspace_stage_spec_comes_from_the_plan_owner():
    from spectramr.data.plane.project.normalization import KSpaceNormalizationTransform

    assert KSpaceNormalizationTransform(percentile=0.9).spec.enabled
