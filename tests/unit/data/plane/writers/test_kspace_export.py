"""The plane k-space export: complex volumes with their imaginary part, volumes assembled in slice
order, a split volume refused. Files, manifests and refusals equal the digests of the retired
Python exporter (``owner_frozen.json``): arrays and attributes through h5py (gzip streams differ),
the manifest bar its on-disk sizes."""

from __future__ import annotations

import json

import numpy as np
import pytest

from spectramr.data.plane.writers import kspace_export as plane
from spectramr.data.plane.writers.kspace_export import (
    KSPACE_EXPORT_MANIFEST,
    KSpaceVolumeExporter,
    is_kspace_export_dir,
    read_kspace_volume,
    write_kspace_volume,
)
from tests.unit.data.plane.writers._frozen import digest, frozen
from tests.utils import h5_fixture as h5fx
from tests.utils.h5py_oracle import h5py

pytestmark = pytest.mark.unit
C, H, W = 3, 8, 6


def _slice(rng, dtype=np.complex64):
    k = rng.standard_normal((C, H, W)) + 1j * rng.standard_normal((C, H, W))
    if np.dtype(dtype).kind != "c":
        k = k.real
    return k.astype(dtype), (k * 0.5).astype(dtype), rng.integers(0, 2, (H, W)).astype(bool)


SEQ = [("R4", "vol A", i) for i in (2, 0, 1)] + [("R8", "vol A", i) for i in (1, 0, 2)]
SEQ += [("R4", "B/2", i) for i in range(2)]
SCENARIOS = {
    "two_rungs_out_of_order": SEQ,
    "duplicate": [("R4", "A", 0), ("R4", "A", 0)],
    "gap_then_finish": [("R4", "A", 0), ("R4", "A", 2), ("R8", "A", 0), ("R4", "B", 0)],
    "rung_interleave": [("R4", "A", 0), ("R4", "B", 0), ("R8", "A", 0)],
    "applied_mismatch": [("R4", "A", 0), ("R4", "A", 1, {"x": 2})],
    "mixed_dtypes": [("R4", "A", 0), ("R4", "A", 1, None, np.complex128)],
    "real_pred": [("R4", "A", 0, None, np.float32)],
}


def _play(module, root, steps, data):
    ex = module.KSpaceVolumeExporter(root, {"run": "r", "n": 3})
    events = []
    for step, payload in zip(steps, data, strict=True):
        rung, fid, i = step[:3]
        applied = step[3] if len(step) > 3 and step[3] is not None else {"scale": 1}
        try:
            ex.add(rung, fid, i, *payload, applied)
        except ValueError as e:
            events.append(("add", str(e).replace(str(root), "ROOT")))
    try:
        events.append(("manifest", ex.finish()))
    except ValueError as e:
        events.append(("finish", str(e)))
        events.append(("retry", ex.finish()))
    return events


def _tree(root):
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def observe_export(module, root, name):
    steps = SCENARIOS[name]
    rng = np.random.default_rng(list(SCENARIOS).index(name))
    data = [_slice(rng, *s[4:5]) for s in steps]
    events = _play(module, root, steps, data)
    for _, m in events:
        if isinstance(m, dict):
            m.pop("bytes_on_disk")
    files = {}
    for f in sorted(root.rglob("*.h5")):
        with h5fx.File(f) as h:
            files[str(f.relative_to(root))] = {
                "attrs": dict(h.attrs),
                "data": {k: h[k][()] for k in h},
            }
    return {"events": events, "tree": _tree(root), "files": files}


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_exports_equal_the_frozen_owner_exports(tmp_path, name):
    assert digest(observe_export(plane, tmp_path / "p", name)) == frozen(f"export[{name}]")
    for f in (tmp_path / "p").rglob("*.h5"):
        got = read_kspace_volume(f)
        with h5fx.File(f) as h:
            assert all(got[k].tobytes() == h[k][()].tobytes() for k in got)
    if (tmp_path / "p" / KSPACE_EXPORT_MANIFEST).exists():
        man = json.loads((tmp_path / "p" / KSPACE_EXPORT_MANIFEST).read_text())
        assert man["bytes_on_disk"].keys() == man["bytes_written"].keys()


def test_write_then_read_round_trips_bytes(tmp_path):
    rng = np.random.default_rng(0)
    pred = (rng.standard_normal((2, 4, 5, 3)) + 1j).astype(np.complex64)
    mask = rng.integers(0, 2, (4, 5, 3)).astype(np.uint8)
    path = tmp_path / "x" / "v.h5"
    plane.write_kspace_volume(path, pred, pred * 2, mask, {"a": "b"})
    got = plane.read_kspace_volume(path)
    assert got["pred"].tobytes() == pred.tobytes()
    assert (
        got["target"].tobytes() == (pred * 2).tobytes() and got["mask"].tobytes() == mask.tobytes()
    )


WRITE_REFUSALS = [
    (np.zeros((1, 2, 2, 1)), np.zeros((1, 2, 2, 1), complex), np.zeros((2, 2, 1))),
    (np.zeros((1, 2, 2, 1), complex), np.zeros((1, 2, 2, 2), complex), np.zeros((2, 2, 1))),
    (np.zeros((2, 2, 1), complex), np.zeros((2, 2, 1), complex), np.zeros((2, 1))),
]


def observe_write_refusal(module, root, args):
    with pytest.raises(ValueError) as got:
        module.write_kspace_volume(root / "x.h5", *args, {})
    return str(got.value)


@pytest.mark.parametrize("index", range(len(WRITE_REFUSALS)))
def test_write_refusals_equal_the_frozen_owner_refusals(tmp_path, index):
    got = observe_write_refusal(plane, tmp_path, WRITE_REFUSALS[index])
    assert digest(got) == frozen(f"write_refusal[{index}]")


def test_a_missing_dataset_is_a_key_error_naming_every_missing_key(tmp_path):
    with h5fx.File(tmp_path / "x.h5", "w") as f:
        f["pred"] = np.zeros(2, np.complex64)
    with pytest.raises(KeyError, match=r"no \['target', 'mask'\] dataset"):
        plane.read_kspace_volume(tmp_path / "x.h5")


def test_the_export_names():
    assert (plane.KSPACE_EXPORT_SUBDIR, plane.KSPACE_EXPORT_MANIFEST) == (
        "kspace_export",
        "kspace_export.json",
    )
    assert (plane.PRED_KEY, plane.TARGET_KEY, plane.MASK_KEY) == ("pred", "target", "mask")


KC, KH, KW = 2, 8, 8
_APPLIED = {"kspace_scale": "batch_kspace_scale", "log_decompressed": True, "unwhitened": False}


def _seeded_slice(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    pred = (rng.standard_normal((KC, KH, KW)) + 1j * rng.standard_normal((KC, KH, KW))).astype(
        np.complex64
    )
    target = (pred + 0.1j).astype(np.complex64)
    mask = np.zeros((KH, KW), dtype=bool)
    mask[:, ::2] = True
    return pred, target, mask


def test_a_volume_round_trips_as_complex64_with_its_imaginary_part(tmp_path):
    pred, target, mask = _seeded_slice(0)
    path = tmp_path / "v.h5"
    write_kspace_volume(path, pred[..., None], target[..., None], mask[..., None], {"a": "b"})
    vol = read_kspace_volume(path)
    assert vol["pred"].dtype == vol["target"].dtype == np.complex64
    assert np.abs(vol["pred"].imag).max() > 0
    np.testing.assert_array_equal(vol["pred"][..., 0], pred)
    np.testing.assert_array_equal(vol["target"][..., 0], target)
    assert vol["mask"].dtype == np.uint8 and vol["mask"][..., 0].sum() == mask.sum()


def test_a_real_array_is_refused_rather_than_written_without_phase(tmp_path):
    pred, target, mask = _seeded_slice(0)
    with pytest.raises(ValueError, match="complex"):
        write_kspace_volume(
            tmp_path / "v.h5", pred.real[..., None], target[..., None], mask[..., None], {}
        )


def test_a_file_without_the_target_is_not_read_as_one(tmp_path):
    """Planted: a first-key fallback would hand back pred as the target (zero error)."""
    path = tmp_path / "v.h5"
    with h5fx.File(path, "w") as f:
        f.create_dataset("pred", data=np.ones((KC, KH, KW, 1), np.complex64))
        f.create_dataset("mask", data=np.ones((KH, KW, 1), np.uint8))
    with pytest.raises(KeyError, match=r"no \[.target.\] dataset"):
        read_kspace_volume(path)


def test_the_exporter_writes_one_file_per_rung_and_volume_and_a_manifest(tmp_path):
    ex = KSpaceVolumeExporter(tmp_path, {"export_kspace": True})
    for fid in ("a", "b"):
        for k in (1, 0, 2):
            for rung in ("R2", "R8"):
                ex.add(rung, fid, k, *_seeded_slice(k), _APPLIED)
    manifest = ex.finish()
    assert manifest["rungs"] == {"R2": ["a.h5", "b.h5"], "R8": ["a.h5", "b.h5"]}
    assert manifest["first_volume_shape"]["R8"] == [KC, KH, KW, 3]
    assert manifest["bytes_written"]["R8"] == 2 * (16 * KC * KH * KW * 3 + KH * KW * 3)
    vol = read_kspace_volume(tmp_path / "R8" / "a.h5")
    np.testing.assert_array_equal(vol["pred"][..., 1], _seeded_slice(1)[0])
    assert json.loads((tmp_path / KSPACE_EXPORT_MANIFEST).read_text())["export_kspace"] is True
    assert is_kspace_export_dir(tmp_path / "R8") and not is_kspace_export_dir(tmp_path)
    assert manifest["applied"] == {"R2": _APPLIED, "R8": _APPLIED}
    with h5fx.File(tmp_path / "R8" / "a.h5", "r") as f:
        assert json.loads(f.attrs["applied"]) == _APPLIED


def test_a_volume_flushed_and_met_again_raises_instead_of_overwriting(tmp_path):
    ex = KSpaceVolumeExporter(tmp_path, {})
    ex.add("R8", "a", 0, *_seeded_slice(0), _APPLIED)
    ex.add("R8", "b", 0, *_seeded_slice(0), _APPLIED)
    with pytest.raises(ValueError, match="already written"):
        ex.add("R8", "a", 1, *_seeded_slice(1), _APPLIED)


def test_a_slice_exported_twice_raises(tmp_path):
    ex = KSpaceVolumeExporter(tmp_path, {})
    ex.add("R8", "a", 0, *_seeded_slice(0), _APPLIED)
    with pytest.raises(ValueError, match="twice"):
        ex.add("R8", "a", 0, *_seeded_slice(0), _APPLIED)


def test_a_rung_whose_applied_transforms_change_midway_raises(tmp_path):
    ex = KSpaceVolumeExporter(tmp_path, {})
    ex.add("R8", "a", 0, *_seeded_slice(0), _APPLIED)
    with pytest.raises(ValueError, match="one rung cannot be exported under both"):
        ex.add("R8", "a", 1, *_seeded_slice(1), {**_APPLIED, "kspace_scale": "input_quantile_0.99"})


@pytest.mark.differential
def test_a_zero_filled_volume_is_written_compressed(tmp_path):
    """gzip level 1: an undersampled volume's zero bins cost almost nothing on disk."""
    rng = np.random.default_rng(0)
    pred = (rng.standard_normal((KC, 64, 64)) + 1j * rng.standard_normal((KC, 64, 64))).astype(
        np.complex64
    )
    pred[:, :, 1::2] = 0
    target, mask = pred.copy(), np.ones((64, 64), dtype=bool)
    ex = KSpaceVolumeExporter(tmp_path, {})
    for k in range(4):
        ex.add("R8", "a", k, pred, target, mask, _APPLIED)
    manifest = ex.finish()
    assert manifest["bytes_on_disk"]["R8"] < 0.8 * manifest["bytes_written"]["R8"]
    with h5py.File(tmp_path / "R8" / "a.h5", "r") as f:
        assert f["pred"].compression == "gzip" and f["pred"].compression_opts == 1
