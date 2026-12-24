"""What each data-result write site puts on disk, pinned by reading it back.

Written against the sites before they were routed through ``WriterService`` and kept unchanged
after, so the consolidation is shown to preserve shape, dtype, header codes, affine, zooms, units,
scaling and values. The sites differ only in what their callers pass (geometry and axis layout).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from spectramr.config.schemas.data import ModeOutputSchema
from spectramr.data.nifti_export import (
    VoxelGeometry,
    write_slice_first_nifti,
    write_slice_last_nifti,
)
from spectramr.data.plane.writers.output_writer import OutputWriter
from spectramr.data.pmps_shard_writer import write_manifest, write_pair
from spectramr.infrastructure.services.metrics_tracker import MetricsTracker
from spectramr.infrastructure.training.strategies.pinn_strategy import (
    ConcretePINNSensitivityStrategy,
)
from tests.utils import h5_fixture as h5fx
from tests.utils.h5py_oracle import h5py
from tests.utils.nibabel_oracle import nib
from tests.utils.png_fixture import open_png

pytestmark = pytest.mark.unit

_GEOM = VoxelGeometry(2.5, 0.8, 0.9, 3, 10, 6, True, "test")
_EYE = np.eye(4).tolist()


def _volume(*shape: int, seed: int = 1, dtype=torch.float64) -> torch.Tensor:
    return torch.rand(*shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def header(path) -> dict:
    img = nib.load(path)
    h = img.header
    return {
        "shape": img.shape,
        "dtype": str(img.get_data_dtype()),
        "qform_code": int(h["qform_code"]),
        "sform_code": int(h["sform_code"]),
        "slope_inter": h.get_slope_inter(),
        "zooms": tuple(float(z) for z in h.get_zooms()),
        "units": h.get_xyzt_units(),
        "affine": np.round(img.affine, 6).tolist(),
    }


def _nifti(shape, affine, zooms, units=("unknown", "unknown")) -> dict:
    return {
        "shape": shape,
        "dtype": "float32",
        "qform_code": 0,
        "sform_code": 2,
        "slope_inter": (None, None),
        "zooms": pytest.approx(zooms),
        "units": units,
        "affine": affine,
    }


# ── OutputWriter (spectramr infer) ──────────────────────────────────────────


@pytest.mark.differential
def test_infer_nifti_is_float32_with_identity_affine_by_default(tmp_path):
    vol = _volume(2, 3, 4)
    [path] = OutputWriter(ModeOutputSchema(), tmp_path).write(vol, "s")
    assert path.name == "s_pred.nii.gz"
    assert header(path) == _nifti((2, 3, 4), _EYE, (1.0, 1.0, 1.0))
    np.testing.assert_array_equal(
        nib.load(path).get_fdata(dtype=np.float32), vol.numpy().astype(np.float32)
    )


@pytest.mark.differential
def test_infer_nifti_carries_the_given_affine(tmp_path):
    aff = np.diag([0.5, 0.7, 2.0, 1.0])
    aff[:3, 3] = [1, 2, 3]
    [path] = OutputWriter(ModeOutputSchema(), tmp_path).write(_volume(2, 3, 4), "s", affine=aff)
    assert header(path) == _nifti((2, 3, 4), aff.tolist(), (0.5, 0.7, 2.0))


@pytest.mark.differential
def test_infer_multi_channel_rounds_and_clips_integers_and_casts_floats(tmp_path):
    cfg = ModeOutputSchema.model_validate(
        {"multi_channel": {"enabled": True, "channels": [
            {"name": "t1", "scale": 1000.0, "offset": 0.4, "dtype": "int16"},
            {"name": "pd", "scale": 70000.0, "dtype": "uint16"},
        ]}}
    )  # fmt: skip
    vol = torch.tensor([[[[0.0012, -40.0], [1.5, 0.25]]]] * 2, dtype=torch.float64).squeeze(1)
    t1, pd = OutputWriter(cfg, tmp_path).write(vol, "s")
    assert [p.name for p in (t1, pd)] == ["s_t1.nii.gz", "s_pd.nii.gz"]
    assert nib.load(t1).get_data_dtype() == np.int16
    np.testing.assert_array_equal(np.asarray(nib.load(t1).dataobj), [[2, -32768], [1500, 250]])
    np.testing.assert_array_equal(np.asarray(nib.load(pd).dataobj), [[84, 0], [65535, 17500]])


def _float16(fmt: str) -> ModeOutputSchema:
    channel = {"name": "h", "dtype": "float16"}
    return ModeOutputSchema.model_validate(
        {"format": fmt, "multi_channel": {"enabled": True, "channels": [channel]}}
    )


def test_infer_float16_is_written_as_npy(tmp_path):
    [path] = OutputWriter(_float16("npy"), tmp_path).write(_volume(1, 2, 3, 4), "s")
    assert np.load(path).dtype == np.float16


def test_infer_float16_cannot_be_written_as_nifti(tmp_path):
    with pytest.raises(Exception, match="float16"):
        OutputWriter(_float16("nifti"), tmp_path).write(_volume(1, 2, 3, 4), "s")


def test_infer_h5_holds_one_float32_dataset_named_data(tmp_path):
    vol = _volume(2, 3, 4)
    [path] = OutputWriter(ModeOutputSchema(format="h5"), tmp_path).write(vol, "s")
    with h5fx.File(path, "r") as f:
        assert list(f) == ["data"] and f["data"].dtype == np.float32
        np.testing.assert_array_equal(f["data"][()], vol.numpy().astype(np.float32))


def test_infer_npy_is_the_float32_array(tmp_path):
    vol = _volume(2, 3, 4)
    [path] = OutputWriter(ModeOutputSchema(format="npy"), tmp_path).write(vol, "s")
    got = np.load(path)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, vol.numpy().astype(np.float32))


# ── nifti_export (SynthSeg export, quality matching) ────────────────────────


@pytest.mark.differential
def test_slice_first_keeps_s_h_w_with_the_geometry_affine_and_mm(tmp_path):
    vol = _volume(3, 10, 6, dtype=torch.float32)
    path = write_slice_first_nifti(tmp_path / "f.nii.gz", vol, _GEOM)
    assert header(path) == _nifti(
        (3, 10, 6), np.round(_GEOM.affine(), 6).tolist(), (2.5, 0.8, 0.9), ("mm", "unknown")
    )
    np.testing.assert_array_equal(np.asarray(nib.load(path).dataobj), vol.numpy())


@pytest.mark.differential
@pytest.mark.parametrize("suffix", [".nii.gz", ".nii"])
def test_slice_last_moves_slices_last_and_permutes_the_affine(tmp_path, suffix):
    vol = _volume(3, 10, 6, dtype=torch.float32)
    path = write_slice_last_nifti(tmp_path / f"l{suffix}", vol, _GEOM)
    aff = _GEOM.affine()
    aff[:, :3] = aff[:, [1, 2, 0]]
    assert header(path) == _nifti(
        (10, 6, 3), np.round(aff, 6).tolist(), (0.8, 0.9, 2.5), ("mm", "unknown")
    )
    np.testing.assert_array_equal(np.asarray(nib.load(path).dataobj), vol.permute(1, 2, 0).numpy())


# ── pmps shard writer (PMPS stage C) ────────────────────────────────────────

_PAIR = {
    k: np.random.default_rng(i).random((2, 5, 4)) for i, k in enumerate(("ulf", "hf", "theta"))
}


@pytest.mark.differential
def test_pmps_nifti_is_channel_last_float32_with_identity_affine(tmp_path):
    rel = write_pair(tmp_path, shard=1, index=2, accepted=True, arrays=_PAIR, fmt="nifti")
    assert rel == [f"accepted/shard_001/pair_000002_{k}.nii.gz" for k in ("ulf", "hf", "theta")]
    for key, r in zip(("ulf", "hf", "theta"), rel, strict=True):
        assert header(tmp_path / r) == _nifti((5, 4, 2), _EYE, (1.0, 1.0, 1.0))
        want = np.moveaxis(_PAIR[key].astype(np.float32), 0, -1)
        np.testing.assert_array_equal(np.asarray(nib.load(tmp_path / r).dataobj), want)


@pytest.mark.differential
@pytest.mark.parametrize("fmt", ["h5", "npz"])
def test_pmps_containers_hold_each_key_as_c_h_w_float32(tmp_path, fmt):
    [rel] = write_pair(tmp_path, shard=0, index=7, accepted=False, arrays=_PAIR, fmt=fmt)
    assert rel == f"rejected/shard_000/pair_000007.{fmt}"
    with (h5py.File if fmt == "h5" else np.load)(tmp_path / rel, "r") as f:
        assert sorted(f.keys()) == ["hf", "theta", "ulf"]
        for key in _PAIR:
            assert f[key].dtype == np.float32
            np.testing.assert_array_equal(f[key][()], _PAIR[key].astype(np.float32))


def test_pmps_manifest_counts_pairs_and_stringifies_unknown_types(tmp_path):
    path = write_manifest(tmp_path, [{"accepted": True}, {"accepted": False}], {"root": tmp_path})
    assert json.loads(path.read_text()) == {
        "n_pairs": 2, "n_accepted": 1, "provenance": {"root": str(tmp_path)},
        "pairs": [{"accepted": True}, {"accepted": False}],
    }  # fmt: skip
    assert path.read_text().startswith('{\n  "n_pairs"')


# ── PNG sites ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("shape, mode", [((4, 5), "L"), ((4, 5, 3), "RGB")])
def test_validation_png_mode_and_pixels(tmp_path, shape, mode):
    arr = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    MetricsTracker._write_image(arr, mode, tmp_path / "v.png")
    img = open_png(tmp_path / "v.png")
    assert img.mode == mode
    np.testing.assert_array_equal(np.asarray(img), arr)


def test_pinn_grey_map_is_min_max_scaled_and_truncated_not_rounded(tmp_path):
    t = torch.tensor([[0.0, 0.999], [0.5, 1.0]])
    ConcretePINNSensitivityStrategy._save_map_as_png(t, tmp_path / "m.png")
    img = open_png(tmp_path / "m.png")
    assert img.mode == "L"
    np.testing.assert_array_equal(np.asarray(img), [[0, 254], [127, 255]])


def test_pinn_hsv_map_is_rgb(tmp_path):
    ConcretePINNSensitivityStrategy._save_map_as_png(
        torch.rand(4, 4), tmp_path / "m.png", colormap="hsv"
    )
    assert open_png(tmp_path / "m.png").mode == "RGB"
