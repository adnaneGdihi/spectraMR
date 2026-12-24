"""``SVDCoilCompressionOnInput`` against ``data/transforms/svd_coil_compression.py``: every
virtual coil equal to the owner's up to its unit factor per slice (float32 rounding), the RSS
target passed, the stamp, refusals and history."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from spectramr.data.plane.device_placement import refused_stages
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import AFFINE, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.svd_coil_compression")


def _entries(coils=6, slices=1, real=False, rss_target=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    # A decaying coil spectrum keeps the leading singular vectors well separated.
    mix = torch.complex(
        torch.randn(coils, coils, generator=g), torch.randn(coils, coils, generator=g)
    )
    mix = mix * torch.linspace(1.0, 0.05, coils)

    def k():
        z = torch.complex(
            torch.randn(coils, 8, 6, slices, generator=g),
            torch.randn(coils, 8, 6, slices, generator=g),
        )
        z = torch.einsum("ij,jhws->ihws", mix, z)
        return torch.stack([z.real, z.imag], 1).flatten(0, 1) if real else z

    out = {
        "input": k(),
        "kspace": k(),
        "mask": (torch.rand(1, 8, 6, slices, generator=g) > 0.5).float(),
    }
    out["target"] = k().abs().pow(2).sum(0, keepdim=True).sqrt() if rss_target else k()
    return out


def _build(tio, entries):
    images = {}
    for name, x in entries.items():
        cls = tio.LabelMap if name == "mask" else tio.ScalarImage
        images[name] = cls(tensor=x.clone(), affine=AFFINE.copy())
    return tio.Subject(images)


def _complex(x, real):
    return torch.complex(x[0::2], x[1::2]) if real else x


def _assert_equal_up_to_phase(a, b, k, real):
    a, b = _complex(a, real), _complex(b, real)
    assert a.shape == b.shape and a.shape[0] == k
    for v in range(k):
        for z in range(a.shape[-1]):
            x, y = a[v, ..., z], b[v, ..., z]
            phase = (x * y.conj()).sum()
            phase = phase / phase.abs()
            assert torch.allclose(x, y * phase, rtol=0, atol=2e-4 * float(x.abs().max())), (v, z)


@pytest.mark.parametrize("solver", ["svd", "eigh"])
@pytest.mark.parametrize("real", [False, True])
@pytest.mark.parametrize("slices", [1, 3])
@pytest.mark.parametrize("lines", [None, 4])
def test_compressed_images_equal_the_owners_up_to_each_virtual_coils_phase(
    solver, real, slices, lines
):
    entries = _entries(slices=slices, real=real)
    kw = {"num_virtual_coils": 3, "calibration_lines": lines, "basis_solver": solver}
    want = owner.SVDCoilCompressionOnInput(**kw)(_build(owner_tio, entries))
    got = P.SVDCoilCompressionOnInput(**kw)(_build(T, entries))
    assert list(want.keys()) == list(got.keys())
    for key in ("input", "kspace", "target"):
        _assert_equal_up_to_phase(want[key].data, got[key].data, 3, real)
    assert torch.equal(want["mask"].data, got["mask"].data)
    seen = "fit_key=input;physical_coils=6;identity=false"
    assert got["coil_compression"] == f"{want['coil_compression']};{seen}"
    assert [n for n, _ in want.applied_transforms] == [n for n, _ in got.applied_transforms]


def test_identity_and_rss_target_are_the_owners():
    entries = _entries(rss_target=True)
    for k in (3, 6, 9):
        want = owner.SVDCoilCompressionOnInput(num_virtual_coils=k)(_build(owner_tio, entries))
        got = P.SVDCoilCompressionOnInput(num_virtual_coils=k)(_build(T, entries))
        assert torch.equal(want["target"].data, got["target"].data)
        seen = f"fit_key=input;physical_coils=6;identity={str(k >= 6).lower()}"
        assert got["coil_compression"] == f"{want['coil_compression']};{seen}"
        if k >= 6:
            assert torch.equal(want["input"].data, got["input"].data)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_virtual_coils": 0},
        {"calibration_lines": 0},
        {"basis_solver": "qr"},
        {"num_virtual_coils": -2.5},
    ],
)
def test_construction_errors_are_the_owners(kwargs):
    with pytest.raises(ValueError) as want:
        owner.SVDCoilCompressionOnInput(**kwargs)
    with pytest.raises(ValueError) as got:
        P.SVDCoilCompressionOnInput(**kwargs)
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize(
    "change",
    [
        lambda e: {k: v for k, v in e.items() if k not in ("input", "kspace")},
        lambda e: {**e, "sensitivity": e["input"].abs()},
        lambda e: {**e, "extra": torch.zeros(5, 8, 6, 1, dtype=torch.complex64)},
        lambda e: {**e, "input": torch.randn(7, 8, 6, 1)},
    ],
)
def test_apply_time_refusals_are_the_owners(change):
    entries = change(_entries())
    with pytest.raises(ValueError) as want:
        owner.SVDCoilCompressionOnInput(num_virtual_coils=2)(_build(owner_tio, entries))
    with pytest.raises(ValueError) as got:
        P.SVDCoilCompressionOnInput(num_virtual_coils=2)(_build(T, entries))
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("composed", [False, True])
@pytest.mark.parametrize("lines", [None, 4])
@pytest.mark.parametrize("fit", ["input", "kspace"])
def test_the_stage_writes_the_whole_stamp(composed, lines, fit):
    stage = P.SVDCoilCompressionOnInput(num_virtual_coils=2, calibration_lines=lines)
    entries = {k: v for k, v in _entries().items() if k in (fit, "kspace", "target")}
    out = (T.Compose([stage]) if composed else stage)(_build(T, entries))
    said = f"calibration_lines={'full_fov' if lines is None else lines};fit_key={fit}"
    assert out["coil_compression"] == (
        f"svd_on_input;num_virtual_coils=2;{said};physical_coils=6;identity=false"
    )


def test_a_chain_runs_it_as_a_stage_and_the_record_is_the_declaration():
    stage = P.SVDCoilCompressionOnInput(num_virtual_coils=2)
    assert native.plane_python_steps(T.Compose([stage])) == []
    assert refused_stages([stage]) == []
    before = stage.applied_record()
    stage(_build(T, _entries()))
    assert stage.applied_record() == before
    assert before["applied"] == "per_sample" and before["num_virtual_coils"] == "2"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("coils", [2, 6])
def test_the_device_chain_gives_the_hosts_batch_and_stamp(coils):
    from spectramr_io import gpu_chain, transfer

    chain = T.Compose([P.SVDCoilCompressionOnInput(num_virtual_coils=3, basis_solver="eigh")])
    items = [_build(T, _entries(coils=coils, seed=n)) for n in range(3)]
    want = native.plane_collate([chain(item) for item in items])
    raw = native.plane_collate(items)
    moved = transfer.to_device(raw, "cuda", False)
    key = gpu_chain.PlaneKey(0, 0, [0, 1, 2])
    got = gpu_chain.run_chain(chain, gpu_chain.chain_input(moved, raw), key=key)
    assert got["coil_compression"] == want["coil_compression"]
    for name in ("input", "kspace", "target"):
        assert torch.equal(got[name]["data"].cpu(), want[name]["data"]), name
