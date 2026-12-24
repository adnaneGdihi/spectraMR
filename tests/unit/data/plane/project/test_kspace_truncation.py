"""``KSpaceTruncation`` against ``data/transforms/kspace_truncation.py``: the k-space window
bitwise in any dtype, image-domain resampling to FFT rounding (real, complex, float64, odd
sizes), affines, ``native_matrix`` and ``voxel_spacing_mm``, refusals and history."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.kspace_truncation")


def _entries(shape=(12, 10, 2), dtype=torch.float32, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = torch.complex64 if dtype == torch.float32 else torch.complex128
    return {
        "kspace": ("scalar", torch.randn(4, *shape, generator=g, dtype=dtype)),
        "input": ("scalar", torch.randn(2, *shape, generator=g, dtype=dtype).to(c)),
        "target": ("scalar", torch.rand(1, *shape, generator=g, dtype=dtype)),
        "other": ("scalar", torch.rand(1, *shape, generator=g, dtype=dtype)),
        "name": "s0",
    }


def _run(entries, size, kspace_dataset):
    want = owner.KSpaceTruncation(size, kspace_dataset)(build(owner_tio, entries))
    got = P.KSpaceTruncation(size, kspace_dataset)(build(T, entries))
    return want, got


@pytest.mark.parametrize("size", [(8, 6), (7, 5), (12, 10), (1, 1)])
@pytest.mark.parametrize("kspace_dataset", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_outputs_are_the_owners(size, kspace_dataset, dtype):
    tol = 2e-6 if dtype == torch.float32 else 1e-12
    atol = dict.fromkeys(("input", "target", "other", "kspace"), tol)
    if kspace_dataset:
        atol = {"other": tol}  # the k-space keys are cut, bitwise
    assert_same(*_run(_entries(dtype=dtype), size, kspace_dataset), atol=atol)


@pytest.mark.parametrize(
    "spacing",
    [torch.tensor([0.5, 0.7], dtype=torch.float64), torch.tensor(0.9), torch.tensor([1, 2])],
)
def test_voxel_spacing_scales_as_the_owners(spacing):
    entries = dict(_entries(), voxel_spacing_mm=spacing)
    want, got = _run(entries, (8, 5), True)
    assert_same(want, got, atol={"other": 2e-6})


def test_refusals_are_the_owners():
    for entries, size, kd in (
        (_entries(), (13, 4), True),
        ({"seg": ("label", torch.ones(1, 8, 8, 1))}, (4, 4), False),
        (
            {"kspace": ("scalar", torch.randn(2, 8, 8, 1)), "voxel_spacing_mm": torch.ones(3)},
            (4, 4),
            True,
        ),
    ):
        with pytest.raises(Exception) as w:
            owner.KSpaceTruncation(size, kd)(build(owner_tio, entries))
        with pytest.raises(type(w.value)) as g:
            P.KSpaceTruncation(size, kd)(build(T, entries))
        assert str(w.value) == str(g.value)
    with pytest.raises(ValueError, match="two positive integers"):
        P.KSpaceTruncation((0, 4), True)


def test_a_call_value_for_a_stage_built_from_its_shell_alone_is_refused_by_name():
    from spectramr.data.plane._native import native

    stage = P.KSpaceTruncation((8, 6), True)
    with pytest.raises(Exception, match='has no option "size"'):
        native.plane_stage_apply(stage, build(T, _entries()), {"size": [4, 4]})


# The closed-form checks of the owner's tests (``transforms/test_kspace_truncation.py``).
def _one(x, size, kspace_dataset):
    return P.KSpaceTruncation(size, kspace_dataset)(build(T, {"input": ("scalar", x)}))["input"]


def test_m4raw_zero_lines_inside_the_window_stay_zero_and_none_are_invented():
    # 256 phase-encode lines (dim -1), 195 acquired about the centre, the rest exactly zero.
    g = torch.Generator().manual_seed(0)
    k = torch.complex(torch.randn(1, 8, 256, generator=g), torch.randn(1, 8, 256, generator=g))
    lo, hi = 256 // 2 - 97, 256 // 2 + 98
    k[..., :lo] = 0
    k[..., hi:] = 0
    out = _one(k.unsqueeze(-1), (8, 128), True).data[..., 0]
    assert torch.equal(out, k[..., 256 // 2 - 64 : 256 // 2 + 64])
    narrow = _one(k.unsqueeze(-1), (8, 240), True).data[..., 0]  # wider than the acquired band
    kept = narrow.abs().sum(-2) > 0
    assert torch.equal(kept, k[..., 256 // 2 - 120 : 256 // 2 + 120].abs().sum(-2) > 0)
    assert int(kept.sum()) == 195


def test_a_constant_image_keeps_its_value_and_parseval_scale_holds():
    from spectramr.infrastructure.physics.fft_ops import fft2c

    out = _one(torch.full((1, 32, 32, 1), 3.0), (16, 16), False).data
    assert out.shape == (1, 16, 16, 1)
    assert torch.allclose(out, torch.full_like(out, 3.0), atol=1e-4)
    yy, xx = torch.meshgrid(torch.arange(32), torch.arange(24), indexing="ij")
    y = (
        torch.cos(2 * torch.pi * (2 * yy / 32 + 1 * xx / 24))
        + 0.5 * torch.sin(2 * torch.pi * (3 * yy / 32))
    )[None, ..., None]
    z = _one(y, (16, 12), False).data
    kept = fft2c(y[..., 0][None])[..., 8:24, 6:18]  # the centred 16 x 12 band of the spectrum
    ratio = (z.pow(2).sum() / kept.abs().pow(2).sum()).item()
    assert ratio == pytest.approx((16 * 12) / (32 * 24), rel=1e-4)


def test_a_planted_tone_survives_at_the_scaled_position_on_a_non_square_grid():
    from spectramr.infrastructure.physics.fft_ops import fft2c

    h, w, fy, fx = 64, 32, 3, 2
    yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    x = torch.cos(2 * torch.pi * (fy * yy / h + fx * xx / w))[None, ..., None]
    z = _one(x, (32, 16), False).data
    k = fft2c(z[0, :, :, 0][None, None])[0, 0]
    peaks = (k.abs() > 0.25 * k.abs().max()).nonzero().tolist()
    centre = (32 // 2, 16 // 2)
    assert sorted(peaks) == sorted(
        [[centre[0] + fy, centre[1] + fx], [centre[0] - fy, centre[1] - fx]]
    )
