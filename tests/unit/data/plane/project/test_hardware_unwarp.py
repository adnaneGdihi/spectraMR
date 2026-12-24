"""``HardwareUnwarp`` on a calibrated (non-zero) JSON artefact: the Rust basis within ulps of the
owner's, no torch QR on the plane path, the degree and dtype refusals, and the construction
refusals as the owner's. The pull-back (shapes x dtypes x Jacobian) and the apply-time errors are
pinned by ``project+[hardware_unwarp]`` in ``_golden_det.py``."""

from __future__ import annotations

import json
from typing import TypedDict

import numpy as np
import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.hardware_warp_artifacts import identity_artifact, write_artifact
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import build
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.hardware_unwarp")

#: A non-diagonal affine: anisotropic voxels, a small rotation, an offset.
AFFINE = np.array(
    [[1.9, 0.2, 0.0, -4.0], [-0.15, 1.4, 0.1, 3.0], [0.0, -0.1, 2.5, -6.0], [0.0, 0, 0, 1]]
)


@pytest.fixture
def artifact(tmp_path):
    a = identity_artifact(
        min_degree=2,
        max_degree=3,
        ball_radius_mm=60.0,
        basis_points_per_axis=6,
        unit_id="unit",
        software_version="v1",
        center_mm=(1.0, -2.0, 3.0),
    )
    a["coeffs"] = [40.0 * (i + 1) * (-1) ** i / len(a["coeffs"]) for i in range(len(a["coeffs"]))]
    return write_artifact(a, tmp_path / "warp.json")


def _entries(dtype=torch.float32, shape=(2, 5, 4, 6)) -> dict:
    g = torch.Generator().manual_seed(0)
    x = torch.randn(shape, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.randn(shape, generator=g, dtype=torch.float64))
    return {"input": ("scalar", x.to(dtype)), "target": ("scalar", x.real.float())}


def _build(tio, entries):
    """``entries`` as scalar images of ``tio`` on the non-diagonal ``AFFINE``."""
    return tio.Subject(
        {k: tio.ScalarImage(tensor=v[1].clone(), affine=AFFINE.copy()) for k, v in entries.items()}
    )


#: Of a block's peak coefficient: the Rust basis (fixed-order Householder QR, triangular solve)
#: against the owner's MKL ``qr`` and ``inv`` (a declared float64-ulp change).
BASIS_RTOL = 1e-11


@pytest.mark.parametrize(("lo", "hi", "radius", "n"), [(2, 3, 60.0, 6), (2, 4, 100.0, 12)])
def test_basis_is_the_owners_within_ulps(lo, hi, radius, n) -> None:
    from spectramr.data.plane._native import native
    from spectramr.infrastructure.physics.hardware_warp_commutator import (
        HarmonicGradientBasis,
        ball_points,
        harmonic_coefficients,
    )

    basis = HarmonicGradientBasis(ball_points(n, radius), hi, lo)
    for degree, (exps, want) in basis.blocks.items():
        h = harmonic_coefficients(degree).flatten().tolist()
        got = torch.tensor(
            native.plane_harmonic_block(n, radius, exps.tolist(), h), dtype=torch.float64
        )
        peak = float(want.abs().max())
        assert torch.allclose(got.reshape(want.shape), want, rtol=0, atol=BASIS_RTOL * peak), degree


def test_the_plane_path_never_reaches_the_torch_qr(artifact, monkeypatch) -> None:
    calls = []

    def spy(name):
        def refuse(*a, **k):
            calls.append(name)
            raise AssertionError(f"torch.linalg.{name} reached from the plane path")

        return refuse

    for name in ("qr", "inv"):
        monkeypatch.setattr(torch.linalg, name, spy(name))
    out = P.HardwareUnwarp(artifact, apply_jacobian=True)(_build(T, _entries()))
    assert "hardware_warp_displacement" in out
    assert calls == []
    # The spy bites: the torch basis the owner builds runs the QR.
    from spectramr.infrastructure.physics.hardware_warp_commutator import (
        HarmonicGradientBasis,
        ball_points,
    )

    with pytest.raises(AssertionError, match=r"torch\.linalg\.qr reached"):
        HarmonicGradientBasis(ball_points(6, 60.0), 3, 2)
    assert calls == ["qr"]


def test_a_degree_above_four_is_refused_at_construction(tmp_path) -> None:
    def path(max_degree):
        a = identity_artifact(
            min_degree=2,
            max_degree=max_degree,
            ball_radius_mm=60.0,
            basis_points_per_axis=6,
            unit_id="unit",
            software_version="v1",
        )
        return write_artifact(a, tmp_path / f"deg{max_degree}.json")

    P.HardwareUnwarp(path(4))
    with pytest.raises(ValueError, match=r"refuses harmonic degree 5 \(max 4\).*not node-stable"):
        P.HardwareUnwarp(path(5))


def test_refusals_are_the_owners(artifact, tmp_path) -> None:
    held = identity_artifact(
        min_degree=2,
        max_degree=2,
        ball_radius_mm=50.0,
        basis_points_per_axis=4,
        unit_id="u",
        software_version="v",
    )
    held["held_out"] = {
        "subject_id": "s9",
        "n_pairs": 1,
        "n_points": 10,
        "rms_before_mm": 1.0,
        "rms_predicted_mm": 0.5,
        "rms_after_mm": 0.4,
    }
    path = write_artifact(held, tmp_path / "held.json")
    bad = {**held, "held_out": None, "basis_points_per_axis": 1}
    bad_path = tmp_path / "bad.json"
    bad_path.write_text(json.dumps(bad))
    cases = (((path,), {}), ((artifact,), {"chunk_size": 0}), ((bad_path,), {}))
    for args, kw in cases:
        with pytest.raises(ValueError) as want:
            owner.HardwareUnwarp(*args, **kw)
        with pytest.raises(ValueError) as got:
            P.HardwareUnwarp(*args, **kw)
        assert str(got.value) == str(want.value)


def test_float16_is_refused_by_name(artifact) -> None:
    e = {"input": ("scalar", torch.ones(1, 3, 4, 5, dtype=torch.float16))}
    with pytest.raises(TypeError, match="half-precision grid"):
        P.HardwareUnwarp(artifact)(build(T, e))


# The closed-form conventions of the owner's tests (``transforms/test_hardware_unwarp.py``): a
# linear ramp is resampled exactly, so the value read at a voxel is the ramp at the observed
# position ``x`` solving ``x + v(x) = r`` and an axis-order mistake shows up as a wrong slope.
class _Knobs(TypedDict):
    min_degree: int
    max_degree: int
    ball_radius_mm: float
    basis_points_per_axis: int
    unit_id: str
    software_version: str


KNOBS: _Knobs = {
    "min_degree": 2,
    "max_degree": 3,
    "ball_radius_mm": 100.0,
    "basis_points_per_axis": 9,
    "unit_id": "swoop-01",
    "software_version": "1.2.3",
}
SHAPE = (24, 16, 12)
RAMP_AFFINE = torch.tensor(
    [[1.0, 0.0, 0.0, -10.0], [0.0, 2.0, 0.0, 5.0], [0.0, 0.0, 3.0, 7.0], [0.0, 0.0, 0.0, 1.0]],
    dtype=torch.float64,
)
SLOPE = torch.tensor([0.05, -0.03, 0.02], dtype=torch.float64)
INTERCEPT = 1.0
R0_VOXEL = (12, 8, 6)


def _world(voxel):
    return RAMP_AFFINE[:3, :3] @ torch.tensor(voxel, dtype=torch.float64) + RAMP_AFFINE[:3, 3]


def _ramp():
    idx = torch.stack(torch.meshgrid(*[torch.arange(n) for n in SHAPE], indexing="ij"), -1)
    world = idx.to(torch.float64) @ RAMP_AFFINE[:3, :3].T + RAMP_AFFINE[:3, 3]
    return (world @ SLOPE + INTERCEPT).to(torch.float32).unsqueeze(0)


def _ramp_subject(data=None):
    image = T.ScalarImage(tensor=_ramp() if data is None else data, affine=RAMP_AFFINE.numpy())
    return T.Subject(input=image)


def _planted(tmp_path):
    """A degree-2 warp scaled to 1.5 mm at the test voxel: (path, coeffs, basis)."""
    from spectramr.infrastructure.physics.hardware_warp_commutator import (
        HarmonicGradientBasis,
        ball_points,
    )

    basis = HarmonicGradientBasis(
        ball_points(KNOBS["basis_points_per_axis"], KNOBS["ball_radius_mm"]), 3, 2
    )
    coeffs = torch.zeros(basis.n_basis, dtype=torch.float64)
    coeffs[basis.block_index(2)] = torch.tensor([0.7, -0.4, 0.2, 0.5, -0.3], dtype=torch.float64)
    v0 = basis.synthesize(coeffs, _world(R0_VOXEL).unsqueeze(0))[0]
    coeffs = coeffs * (1.5 / float(v0.norm()))
    art = identity_artifact(**KNOBS)
    art["coeffs"] = coeffs.tolist()
    return write_artifact(art, tmp_path / "planted.json"), coeffs, basis


def _observed(basis, coeffs, r):
    """Independent solve of ``x + v(x) = r`` (eight iterations, far past convergence)."""
    x = r.clone()
    for _ in range(8):
        x = r - basis.synthesize(coeffs, x.unsqueeze(0))[0]
    return x


@pytest.mark.parametrize("jacobian", [False, True])
def test_an_identity_artifact_returns_the_input_unchanged(tmp_path, jacobian) -> None:
    path = write_artifact(identity_artifact(**KNOBS), tmp_path / "identity.json")
    subject = _ramp_subject()
    before = subject["input"].data.clone()
    out = P.HardwareUnwarp(path, apply_jacobian=jacobian)(subject)
    assert torch.allclose(out["input"].data, before, atol=1e-6, rtol=0.0)
    assert torch.count_nonzero(out["hardware_warp_displacement"].data) == 0


def test_a_planted_warp_reads_the_observed_position(tmp_path) -> None:
    path, coeffs, basis = _planted(tmp_path)
    r0 = _world(R0_VOXEL)
    v0 = basis.synthesize(coeffs, r0.unsqueeze(0))[0]
    x0 = _observed(basis, coeffs, r0)
    out = P.HardwareUnwarp(path)(_ramp_subject())
    expected = float(x0 @ SLOPE + INTERCEPT)
    assert out["input"].data[0][R0_VOXEL].item() == pytest.approx(expected, abs=1e-5)
    # Reading at r + v(r), the other sign, is measurably different at this voxel.
    assert abs(expected - float((r0 + v0) @ SLOPE + INTERCEPT)) > 1e-3
    stored = out["hardware_warp_displacement"].data[:, *R0_VOXEL].to(torch.float64)
    assert torch.allclose(stored, x0 - r0, atol=1e-5)


def test_unwarping_an_observed_image_returns_the_anatomy(tmp_path) -> None:
    path, coeffs, basis = _planted(tmp_path)
    idx = torch.stack(torch.meshgrid(*[torch.arange(n) for n in SHAPE], indexing="ij"), -1)
    world = idx.to(torch.float64).reshape(-1, 3) @ RAMP_AFFINE[:3, :3].T + RAMP_AFFINE[:3, 3]
    observed = ((world + basis.synthesize(coeffs, world)) @ SLOPE + INTERCEPT).reshape(SHAPE)
    out = P.HardwareUnwarp(path)(_ramp_subject(observed.to(torch.float32).unsqueeze(0)))
    anatomy = (world @ SLOPE + INTERCEPT).reshape(SHAPE)
    interior = (slice(2, -2),) * 3
    assert torch.allclose(
        out["input"].data[0][interior].to(torch.float64), anatomy[interior], atol=2e-3
    )


def test_the_jacobian_divides_by_the_volume_element_ratio(tmp_path) -> None:
    path, coeffs, basis = _planted(tmp_path)
    x0 = _observed(basis, coeffs, _world(R0_VOXEL))
    eps = 1e-3
    grad = torch.stack(
        [
            (
                basis.synthesize(coeffs, (x0 + eps * e).unsqueeze(0))[0]
                - basis.synthesize(coeffs, (x0 - eps * e).unsqueeze(0))[0]
            )
            / (2 * eps)
            for e in torch.eye(3, dtype=torch.float64)
        ],
        dim=-1,
    )
    det = float(torch.linalg.det(torch.eye(3, dtype=torch.float64) + grad))
    out = P.HardwareUnwarp(path, apply_jacobian=True)(_ramp_subject())
    assert det != pytest.approx(1.0, abs=1e-3)
    assert out["input"].data[0][R0_VOXEL].item() == pytest.approx(
        float(x0 @ SLOPE + INTERCEPT) / det, abs=1e-5
    )


def test_a_complex_image_is_resampled_per_component(tmp_path) -> None:
    path, coeffs, basis = _planted(tmp_path)
    ramp = _ramp()
    out = P.HardwareUnwarp(path)(_ramp_subject(torch.complex(ramp, 2.0 * ramp)))
    expected = float(_observed(basis, coeffs, _world(R0_VOXEL)) @ SLOPE + INTERCEPT)
    value = out["input"].data[0][R0_VOXEL]
    assert value.real.item() == pytest.approx(expected, abs=1e-5)
    assert value.imag.item() == pytest.approx(2.0 * expected, abs=1e-5)
