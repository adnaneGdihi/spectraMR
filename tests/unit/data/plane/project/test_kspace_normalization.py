"""``KSpaceNormalizationTransform`` against ``data/transforms/normalization.py``: each scale
domain on complex and interleaved real k-space, log scaling and the centre patch (including the
owner's magnitude-shape patch on interleaved input), reference selection (``kspace_source``), the stamps, float64, refusals and history.

The ``kspace`` domain quantile is bitwise for complex input; interleaved input goes through
``compute_magnitude``'s float32 ``sqrt``, which torch does not round correctly, so 1e-6 there.
The image domains run an FFT, so they agree to float32 rounding (1e-5)."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.stage_common.stage_keys import FULL_COIL_REFERENCE_KEY
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.normalization")

KEYS = ("input", "target", "kspace", "kspace_source", "Image", "kspace_scale")


def _entries(complex_input=True, coils=2, seed=0, extra=()):
    g = torch.Generator().manual_seed(seed)

    def k(scale=1.0):
        z = torch.complex(
            torch.randn(coils, 16, 12, 2, generator=g), torch.randn(coils, 16, 12, 2, generator=g)
        )
        z = z * scale
        if complex_input:
            return z
        return torch.stack([z.real, z.imag], 1).reshape(2 * coils, 16, 12, 2)

    out = {
        "input": ("scalar", k()),
        "target": ("scalar", k(3.0)),
        "Image": ("scalar", torch.rand(1, 16, 12, 2, generator=g)),
    }
    for name in extra:
        out[name] = ("scalar", k(5.0))
    return out


def _run(entries, atol=1e-5, **kw):
    want = owner.KSpaceNormalizationTransform(**kw)(build(owner_tio, entries))
    got = P.KSpaceNormalizationTransform(**kw)(build(T, entries))
    assert_same(want, got, atol=dict.fromkeys(KEYS, atol) if atol else None)
    return want, got


DOMAINS = [
    {"scale_domain": "kspace"},
    {"scale_domain": "kspace", "log_scaling": True, "center_fraction": 0.25},
    {"scale_domain": "image"},
    {"scale_domain": "image", "log_scaling": True},
    {"scale_domain": "acs", "center_fraction": 0.2, "phase_encode_axis": -1},
    {"scale_domain": "acs", "center_fraction": 0.2, "phase_encode_axis": -2},
    {"scale_domain": "acs_window", "center_fraction": 0.3},
]


@pytest.mark.parametrize("kw", DOMAINS)
@pytest.mark.parametrize("complex_input", [True, False])
@pytest.mark.parametrize("reference", ["target", "input"])
def test_every_domain_is_the_owners(kw, complex_input, reference):
    exact = kw["scale_domain"] == "kspace" and complex_input and not kw.get("log_scaling")
    _run(_entries(complex_input), atol=None if exact else 1e-5, scale_reference=reference, **kw)


def test_the_stamps_are_the_owners():
    want, got = _run(_entries(), atol=None)
    for k in ("kspace_scale", "kspace_log_scaled", "kspace_normalized"):
        assert type(got[k]) is type(want[k]), k
    assert got["kspace_scale"].dtype == torch.float32 and got["kspace_scale"].shape == ()


def test_the_patch_is_cut_on_the_magnitude_axes_for_interleaved_input():
    kw = {"scale_domain": "kspace", "log_scaling": True, "center_fraction": 0.5}
    _run(_entries(complex_input=False, coils=1), atol=1e-6, **kw)
    assert P.KSpaceNormalizationTransform._patch_dims == "owner_magnitude_shape"


@pytest.mark.parametrize("reference", ["target", "input"])
def test_kspace_source_scales_itself_and_never_supplies_the_reference(reference):
    _run(_entries(extra=("kspace_source",)), scale_reference=reference)


def test_a_subject_without_kspace_is_untouched():
    _run({"Image": _entries()["Image"]}, atol=None)


@pytest.mark.parametrize("complex_input", [True, False])
def test_float64_is_the_owners(complex_input):
    entries = {
        k: (kind, x.to(torch.complex128 if x.is_complex() else torch.float64))
        for k, (kind, x) in _entries(complex_input).items()
    }
    _run(entries, atol=1e-6, log_scaling=True)


def test_errors_are_the_owners():
    for kw in (
        {"scale_reference": "both"},
        {"scale_domain": "fourier"},
        {"scale_domain": "acs", "phase_encode_axis": -1},
        {"scale_domain": "acs_window", "center_fraction": 1.5},
        {"scale_domain": "acs", "center_fraction": 0.1, "phase_encode_axis": 0},
    ):
        with pytest.raises(ValueError) as want:
            owner.KSpaceNormalizationTransform(**kw)
        with pytest.raises(ValueError) as got:
            P.KSpaceNormalizationTransform(**kw)
        assert str(got.value) == str(want.value)
    cases = [
        ({"target": _entries()["target"]}, {"scale_reference": "input"}, KeyError),
        ({"input": ("scalar", torch.randn(3, 8, 8, 1))}, {"scale_domain": "image"}, ValueError),
        ({"input": ("scalar", torch.randn(3, 8, 8, 1))}, {"log_scaling": True}, ValueError),
    ]
    for entries, kw, err in cases:
        with pytest.raises(err) as want:
            owner.KSpaceNormalizationTransform(**kw)(build(owner_tio, entries))
        with pytest.raises(err) as got:
            P.KSpaceNormalizationTransform(**kw)(build(T, entries))
        assert str(got.value) == str(want.value)


SIBLINGS = ("input_alt", "heldout_a", "heldout_b", "target_alt", FULL_COIL_REFERENCE_KEY)


@pytest.mark.parametrize("with_kspace", [True, False])
def test_every_sibling_image_is_served_on_the_reference_scale(with_kspace):
    # input_alt, the held-out repetitions, target_alt and the full-coil reference are divided by the
    # one published scale, so the model and the judge see them on the range the input was trained on.
    g = torch.Generator().manual_seed(5)
    keys = ("target", "input", *SIBLINGS)
    raw = {k: torch.randn(2, 8, 8, 1, generator=g) * 30 for k in keys}
    entries = {k: ("scalar", v) for k, v in raw.items()}
    if with_kspace:
        entries["kspace"] = ("scalar", raw["target"])
    out = P.KSpaceNormalizationTransform(log_scaling=False)(build(T, entries))
    scale = out["kspace_scale"]
    assert float(scale) > 1.0
    for key in keys:
        torch.testing.assert_close(out[key].data * scale, raw[key], rtol=1e-4, atol=1e-6)
        assert not torch.equal(out[key].data, raw[key]), key
