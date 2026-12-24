"""Parity of the plane ``UniversalMRIDataset`` (fastmri_h5) with its owner on small synthetic files:
same length and order, and per item the same keys in the same order, image aliasing, dtypes,
shapes, bytes and affines; the owner's errors; the refusals of what is not ported."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tests.fixtures.m4raw_phantom import header
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.collation._same import bits
from tests.utils import h5_fixture as h5fx
from tests.utils.image_domain_crop_reference import crop_or_pad_kspace_in_image_domain

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.universal", exc_type=ImportError)

owner_mod = twin(__name__, "spectramr.data.datasets.universal_dataset")

S, C, H, W = 3, 2, 8, 8


def _kspace(seed: int, shape=(S, C, H, W), dtype=np.complex64) -> np.ndarray:
    g = np.random.default_rng(seed)
    return (g.standard_normal(shape) + 1j * g.standard_normal(shape)).astype(dtype)


def _write(path: Path, *, kspace=None, recon=True, head=True, attrs_header=False) -> str:
    with h5fx.File(path, "w") as f:
        if kspace is not None:
            f["kspace"] = kspace
        if recon:
            f["reconstruction_rss"] = np.abs(_kspace(9, (S, H, W))).astype(np.float32)
        if head and attrs_header:
            f.attrs["ismrmrd_header"] = header()
        elif head:
            f["ismrmrd_header"] = header()
        f.attrs["acquisition"] = "AXT2"
    return str(path)


@pytest.fixture
def files(tmp_path):
    k = _kspace(1)
    return {
        "multicoil": _write(tmp_path / "file_brain_AXT2_0.h5", kspace=k),
        "pair": _write(
            tmp_path / "pair_T1w.h5",
            kspace=np.stack([k.real, k.imag], -1).astype(np.float32),
            attrs_header=True,
        ),
        "c128": _write(tmp_path / "c128.h5", kspace=_kspace(2, dtype=np.complex128), head=False),
        "single": _write(tmp_path / "single.h5", kspace=_kspace(3, (S, H, W))),
        "image": _write(tmp_path / "image_only.h5"),
        # 8x6 against a 64x64 header: ambiguous orientation, so neither side stamps a spacing
        "rect": _write(tmp_path / "rect.h5", kspace=_kspace(4, (S, C, H, 6))),
    }


def _records(files, sliced: bool):
    out = []
    for i, (name, path) in enumerate(files.items()):
        base = {"primary_path": path, "file_id": name, "subject_id": f"sub-{i % 2}"}
        base["contrast"] = "T1" if i % 2 else "T2"
        base["field_strength"] = 1.5 + i
        if i == 1:
            base["pairing_status"] = "unpaired_ulf"
        out += [dict(base, slice_index=s) for s in range(S)] if sliced else [base]
    return out


def _close(g, w) -> bool:
    scale = float(w.abs().max()) if w.numel() else 1.0
    return torch.allclose(g, w, rtol=1e-5, atol=1e-6 * max(scale, 1.0))


def assert_same_item(got, want, exact: bool = True) -> None:
    assert list(got.keys()) == list(want.keys())
    for k in want:
        g, w = got[k], want[k]
        if hasattr(w, "affine"):
            assert (g.data.dtype, tuple(g.data.shape)) == (w.data.dtype, tuple(w.data.shape)), k
            same = torch.equal(bits(g.data), bits(w.data)) if exact else _close(g.data, w.data)
            assert same, f"{k}: values differ"
            assert np.array_equal(np.asarray(g.affine), np.asarray(w.affine)), k
        elif isinstance(w, torch.Tensor):
            assert (g.dtype, tuple(g.shape)) == (w.dtype, tuple(w.shape)), k
            assert torch.equal(bits(g), bits(w)), k
        else:
            assert g == w, k
    names = list(want.keys())
    for a in names:
        for b in names:
            if hasattr(want[a], "affine") and hasattr(want[b], "affine"):
                assert (got[a] is got[b]) == (want[a] is want[b]), (a, b)


KW = {
    "contrast_map": {"T1": 0, "T2": 3},
    "target_field_strength": 3.0,
    "record_field_strength": True,
    "load_sensitivity": False,
}
# The fixture mixes k-space and image-only files, which the plane serves only when declared.
PKW = {**KW, "domain_mix": "per_file"}


@pytest.mark.parametrize("sliced", [False, True])
@pytest.mark.parametrize("mode", ["none", "flatten", "svd"])
def test_items_match_the_owner(files, sliced, mode):
    records = _records(files, sliced)
    want = owner_mod.UniversalMRIDataset(records, coil_processing_mode=mode, **KW)
    got = plane_mod.UniversalMRIDataset(records, coil_processing_mode=mode, **PKW)
    assert len(got) == len(want) == len(records)
    for i in range(len(want)):
        assert_same_item(got[i], want[i])
    assert "voxel_spacing_mm" in got[0] and "voxel_spacing_mm" not in got[len(got) - 1]


@pytest.mark.parametrize("sliced", [False, True])
@pytest.mark.parametrize("mode", ["rss", "rss_image", "magnitude"])
def test_combining_modes_match_the_owner(files, sliced, mode):
    records = _records(files, sliced)
    want = owner_mod.UniversalMRIDataset(records, coil_processing_mode=mode, **KW)
    got = plane_mod.UniversalMRIDataset(records, coil_processing_mode=mode, **PKW)
    for i in range(len(want)):
        # allclose: torch's float32 sqrt is not correctly rounded (1 ulp), the kernel's is
        assert_same_item(got[i], want[i], exact=False)


def _plan(axes):
    from spectramr.data.plane_spec.coil_plan import CoilPlan

    return CoilPlan("none", axes, True, None, None, None)


def _composable_axes() -> list[tuple[str, str, str, str]]:
    from itertools import product

    from spectramr.config.schemas.loader import legacy_mode_of_axes

    grid = product(["rss", "none"], ["source", "image", "kspace"], ["complex", "magnitude"])
    axes = [("none", *a) for a in grid]
    axes.append(("none", "rss", "kspace", "real_interleaved"))
    return [a for a in axes if legacy_mode_of_axes(*a) is None]


PLANS = _composable_axes()


@pytest.mark.parametrize("axes", PLANS)
def test_composable_coil_plans_match_the_owner(files, axes):
    plan = _plan(axes)
    assert plan.block_mode is None
    records = _records(files, True)
    want = owner_mod.UniversalMRIDataset(records, coil_plan=plan, **KW)
    got = plane_mod.UniversalMRIDataset(records, coil_plan=plan, **PKW)
    for i in range(len(want)):
        assert_same_item(got[i], want[i], exact=False)
    with pytest.raises(ValueError, match="chain-owned"):
        plane_mod.UniversalMRIDataset(records, coil_plan=_plan(("svd", *axes[1:])), **PKW)


def test_rss_volume_pairing_owner_and_correct(tmp_path):
    path = _write(tmp_path / "even.h5", kspace=_kspace(5, (4, C, H, W)), recon=False)
    volume = [{"primary_path": path}]
    want = owner_mod.UniversalMRIDataset(volume, coil_processing_mode="rss")[0]["kspace"].data
    owner_rule = plane_mod.UniversalMRIDataset(volume, coil_processing_mode="rss")[0]
    assert tuple(want.shape) == (2, H, W, 2)  # adjacent slices fused as re/im
    assert _close(owner_rule["kspace"].data, want)
    fixed = plane_mod.UniversalMRIDataset(
        volume, coil_processing_mode="rss", rss_volume_pairing="zero_imag"
    )[0]["kspace"].data
    assert tuple(fixed.shape) == (2, H, W, 4)
    slices = [{"primary_path": path, "slice_index": j} for j in range(4)]
    per_slice = owner_mod.UniversalMRIDataset(slices, coil_processing_mode="rss")
    for j in range(4):
        assert _close(fixed[..., j : j + 1], per_slice[j]["kspace"].data)
    with pytest.raises(ValueError, match="rss_volume_pairing"):
        plane_mod.UniversalMRIDataset(volume, rss_volume_pairing="halves")


def test_index_pickles_and_digest_tracks_the_records(files):
    records = _records(files, True)
    ds = plane_mod.UniversalMRIDataset(records, **PKW)
    back = pickle.loads(pickle.dumps(ds))
    assert back.digest == ds.digest and len(back) == len(ds)
    assert_same_item(back[4], ds[4])
    other = plane_mod.UniversalMRIDataset(records[::-1], **PKW)
    assert other.digest != ds.digest
    assert dict(ds._core.groups()) == {"sub-0": 9, "sub-1": 9}


def _raised(fn):
    with pytest.raises(Exception) as info:
        fn()
    return info.type, str(info.value)


def test_errors_match_the_owner(files, tmp_path):
    empty = _write(tmp_path / "empty.h5", recon=False)
    bad = tmp_path / "corrupt.h5"
    bad.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 64)
    cases = {
        "no data": [{"primary_path": empty}],
        "slice out of range": [{"primary_path": files["multicoil"], "slice_index": S}],
    }
    for name, records in cases.items():
        want = _raised(lambda r=records: owner_mod.UniversalMRIDataset(r)[0])
        got = _raised(lambda r=records: plane_mod.UniversalMRIDataset(r)[0])
        assert got[0] is want[0], name
        if name == "no data":
            assert got[1] == want[1]
    missing = [{"primary_path": str(tmp_path / "missing.h5")}]
    with pytest.raises(OSError):
        owner_mod.UniversalMRIDataset(missing)[0]
    with pytest.raises(OSError):
        plane_mod.UniversalMRIDataset(missing)[0]
    # The owner raises h5py's RuntimeError on its default backend and this OSError (same text)
    # on the native reader backend, which the plane reads through.
    with pytest.raises(OSError, match="not a readable HDF5 file"):
        plane_mod.UniversalMRIDataset([{"primary_path": str(bad)}])[0]


@pytest.mark.parametrize("size", [(5, 6), (11, 7), (8, 8)])
def test_image_domain_crop_matches_the_torch_reference(files, size):
    records = [{"primary_path": files["multicoil"], "slice_index": s} for s in range(S)]
    whole = plane_mod.UniversalMRIDataset(records)
    got = plane_mod.UniversalMRIDataset(records, image_domain_crop_or_pad=size)
    for i in range(len(records)):
        want = crop_or_pad_kspace_in_image_domain(whole[i]["kspace"].data, size)
        item = got[i]
        assert _close(item["kspace"].data, want)
        assert item["input"] is item["kspace"] and item["target"].data.shape == want.shape


def test_image_domain_crop_keeps_unacquired_columns_exact_zeros(tmp_path):
    k = _kspace(5)
    k[..., :2] = 0
    records = [{"primary_path": _write(tmp_path / "partial.h5", kspace=k), "slice_index": 0}]
    whole = plane_mod.UniversalMRIDataset(records)[0]["kspace"].data
    got = plane_mod.UniversalMRIDataset(records, image_domain_crop_or_pad=(6, 6))[0]["kspace"].data
    want = crop_or_pad_kspace_in_image_domain(whole, (6, 6))
    assert _close(got, want) and torch.equal(got == 0, want == 0) and (want == 0).any()


def test_options_not_ported_raise_by_name(files):
    rec = [{"primary_path": files["multicoil"]}]
    for kw, word in [
        ({"io_strategy": "dicom"}, "io_strategy"),
        ({"paired_io_strategy": "nifti"}, "paired_io_strategy"),
    ]:
        with pytest.raises(NotImplementedError, match=word):
            plane_mod.UniversalMRIDataset(rec, **kw)
    with pytest.raises(ValueError, match="Unknown coil_processing_mode"):
        plane_mod.UniversalMRIDataset(rec, coil_processing_mode="bogus")
    with pytest.raises(NotImplementedError, match="sensitivity_path"):
        plane_mod.UniversalMRIDataset([dict(rec[0], sensitivity_path="/x.pt")])
    with pytest.raises(TypeError):
        plane_mod.UniversalMRIDataset(rec, bogus=1)
    with pytest.raises(ValueError, match="normalize_kspace=True"):
        plane_mod.UniversalMRIDataset.refuse_unbuilt(index=rec, normalize_kspace=True)


def test_chain_owned_options_raise_only_where_nothing_reads_them(files):
    rec = [{"primary_path": files["multicoil"]}]
    for kw in (
        {"kspace_percentile": 0.995},
        {"log_scaling": True},
        {"num_virtual_coils": 8},
        {"svd_calibration_lines": 24},
    ):
        with pytest.raises(ValueError, match=rf"^\[UniversalMRIDataset\] {next(iter(kw))}="):
            plane_mod.UniversalMRIDataset(rec, **kw)
    on = {"normalize_kspace": True, "transform": lambda s: s}
    plane_mod.UniversalMRIDataset(rec, kspace_percentile=0.995, log_scaling=True, **on)
    plane_mod.UniversalMRIDataset(
        rec, coil_processing_mode="svd", num_virtual_coils=8, svd_calibration_lines=24
    )


def test_the_core_refuses_unknown_and_missing_options(files):
    from spectramr.data.plane._native import native

    src = plane_mod.SOURCE
    entries, head = [(files["multicoil"], None, "g", [], [])], "head.CoilCombineTransform."
    options = [
        (f"{head}method", "none"),
        (f"{head}pairing", "slice_interleave"),
        ("precision", "single"),
        ("compute", None),
    ]
    native.DatasetIndex(src.kind, entries, src.options(options))
    with pytest.raises(ValueError, match="bogus"):
        native.DatasetIndex(src.kind, entries, src.options([*options, ("bogus", 1)]))
    with pytest.raises(ValueError, match="coil_combine"):
        native.DatasetIndex(src.kind, entries, src.options([*options, ("coil_combine", "rss")]))
    with pytest.raises(ValueError, match="channel_groups"):
        native.DatasetIndex(
            src.kind, entries, src.options([*options, (f"{head}channel_groups", 1)])
        )
    with pytest.raises(ValueError, match='pins option "mount"'):
        native.DatasetIndex(src.kind, entries, src.options([*options, (f"{head}mount", "chain")]))
    with pytest.raises(ValueError, match="pairing"):
        native.DatasetIndex(src.kind, entries, src.options([options[0], *options[2:]]))


def _same_batch(a, b) -> None:
    if isinstance(a, dict):
        assert list(a) == list(b)
        for k in a:
            _same_batch(a[k], b[k])
    elif isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and torch.equal(bits(a), bits(b))
    elif isinstance(a, list | tuple):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same_batch(x, y)
    elif isinstance(a, np.ndarray):
        assert np.array_equal(a, b)
    else:
        assert a == b


def test_rust_built_subjects_run_through_a_plane_chain_and_the_loader(files):
    from spectramr.data import plane as P

    records = [r for r in _records(files, True) if "rect" not in r["primary_path"]]
    chain = P.Compose([P.Flip(axes=(1,)), P.CropOrPad((4, 4, 1))])
    ours = plane_mod.UniversalMRIDataset(records, transform=chain, **PKW)
    raw = plane_mod.UniversalMRIDataset(records, **PKW)
    rebuilt = []
    for i in range(len(raw)):
        new: dict[int, Any] = {}
        fields = {}
        for k, v in raw[i].items():
            if hasattr(v, "affine"):
                v = new.setdefault(id(v), P.ScalarImage(tensor=v.data, affine=v.affine))
            fields[k] = v
        rebuilt.append(P.Subject(**fields))
    theirs = P.SubjectsDataset(rebuilt, transform=chain)
    for workers in (0, 2):
        a = list(P.SubjectsLoader(ours, batch_size=3, num_workers=workers))
        b = list(P.SubjectsLoader(theirs, batch_size=3, num_workers=workers))
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            _same_batch(x, y)


def test_the_transform_runs_on_a_private_item(files):
    from tests.unit.data.plane.datasets._fresh_call import assert_runs_on_a_private_item

    # input is the kspace object and target shares its tensor: the write must stay on input
    ds = plane_mod.UniversalMRIDataset(_records(files, True), coil_processing_mode="none", **PKW)
    assert_runs_on_a_private_item(ds)


def _one(files, **record):
    return [{"primary_path": files["multicoil"], "contrast": "T1", **record}]


def test_subject_id_is_stamped_as_text_only_when_the_record_carries_one(files):
    stamped = plane_mod.UniversalMRIDataset(_one(files, subject_id=7), **PKW)[0]
    assert stamped["subject_id"] == "7"
    assert "subject_id" not in plane_mod.UniversalMRIDataset(_one(files), **PKW)[0]


def test_record_field_strength_is_stamped_only_when_asked_and_present(files):
    on = {**PKW, "record_field_strength": True}
    off = {**PKW, "record_field_strength": False}
    record = _one(files, field_strength=0.3)
    assert float(plane_mod.UniversalMRIDataset(record, **on)[0]["field_strength"]) == (
        pytest.approx(0.3)
    )
    assert "field_strength" not in plane_mod.UniversalMRIDataset(record, **off)[0]
    assert "field_strength" not in plane_mod.UniversalMRIDataset(_one(files), **on)[0]


@pytest.mark.parametrize("bad", [0.0, -1.5])
def test_a_non_positive_record_field_strength_raises(files, bad):
    with pytest.raises(ValueError, match="not > 0"):
        plane_mod.UniversalMRIDataset(
            _one(files, field_strength=bad), **{**PKW, "record_field_strength": True}
        )
