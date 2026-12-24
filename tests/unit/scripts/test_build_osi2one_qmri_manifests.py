"""``scripts/data/build_osi2one_qmri_manifests.py`` on a synthetic copy of the archive's layout."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py", reason="OSI2ONE builder NOT TESTED: h5py is missing")
nib = pytest.importorskip("nibabel", reason="OSI2ONE builder NOT TESTED: nibabel is missing")

_PATH = Path(__file__).resolve().parents[3] / "scripts/data/build_osi2one_qmri_manifests.py"
_SPEC = importlib.util.spec_from_file_location("build_osi2one", _PATH)
assert _SPEC and _SPEC.loader
osi = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(osi)

_N, _TE = 16, 0.016


def _t2_ms() -> np.ndarray:
    """An asymmetric phantom, so a wrong flip or shift is visible."""
    t2 = np.zeros((_N, _N), np.float32)
    t2[3:13, 2:12] = 80.0
    t2[4:7, 3:6] = 40.0
    t2[9:12, 8:11] = 120.0
    t2[5, 9], t2[10, 4] = 250.0, 5.0
    return t2


def _tree(root: Path, *, reverse: bool = True, stamp_gap: float = _TE, twice: bool = False) -> None:
    """The T2 scan: volumes in reverse echo order, the map transposed and rolled by (1, 1)."""
    folder = root / "2025_tse_cart_t2_mapping"
    folder.mkdir(parents=True)
    t2 = _t2_ms()
    te = 1e3 * _TE * np.arange(1, 5)
    echoes = [np.where(t2 > 0, np.exp(-t / np.maximum(t2, 1.0)), 0.0) for t in te]
    volumes = np.stack(echoes[::-1] if reverse else echoes, axis=-1).astype(np.float32)
    nib.save(nib.Nifti1Image(volumes, np.eye(4)), folder / "image_mag.nii")
    shipped = np.roll(t2, (1, 1), axis=(0, 1)).T
    nib.save(nib.Nifti1Image(shipped[..., None], np.eye(4)), folder / "t2_map.nii")
    meta = {"sequence": {"definitions": {"TE": _TE, "FOV": [0.16, 0.16, 0.01]}}}
    (folder / "meta.json").write_text(json.dumps(meta))
    with h5py.File(folder / "acquisition_data.h5", "w") as handle:
        lines = handle.create_group("receive_data")
        for echo, image in enumerate(echoes):
            kspace = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image.T)))
            for lin in range(_N):
                line = lines.create_group(f"{echo:02d}_{lin:02d}")
                line["processed_data"] = kspace[lin]
                line.attrs["time_stamp"] = lin * 1.0 + echo * stamp_gap
                labels = line.create_group("labels")
                labels.attrs["ECO"], labels.attrs["LIN"] = echo, 0 if twice else lin


def test_echoes_are_written_in_acquisition_order_on_the_map_s_grid(tmp_path: Path) -> None:
    _tree(tmp_path / "src")
    record = osi.build_scan("t2", tmp_path / "src", tmp_path / "out")
    assert record["source_volume_order"] == [3, 2, 1, 0]
    assert record["te_ms"] == [16.0, 32.0, 48.0, 64.0]
    series = np.stack([nib.load(p).get_fdata()[..., 0] for p in record["input_paths"]])
    reference = nib.load(record["map_paths"]["t2"]).get_fdata()[..., 0]
    known = np.isfinite(reference)
    fitted = 16.0 / np.log(series[0][known] / series[1][known])
    np.testing.assert_allclose(fitted, reference[known], rtol=1e-3)


def test_the_reference_is_nan_outside_the_phantom_and_where_clipped(tmp_path: Path) -> None:
    _tree(tmp_path / "src")
    record = osi.build_scan("t2", tmp_path / "src", tmp_path / "out")
    reference = nib.load(record["map_paths"]["t2"]).get_fdata()[..., 0]
    assert np.isnan(reference[_t2_ms() == 0]).all() and np.isnan(reference[5, 9])
    assert record["clipped_reference_voxels"] == 1


@pytest.mark.parametrize(
    ("planted", "says"),
    [({"stamp_gap": 0.02}, "echo spacing"), ({"twice": True}, "acquired twice")],
)
def test_planted_a_raw_file_that_contradicts_the_header_raises(tmp_path, planted, says) -> None:
    _tree(tmp_path / "src", **planted)
    with pytest.raises(ValueError, match=says):
        osi.build_scan("t2", tmp_path / "src", tmp_path / "out")


def test_planted_a_volume_no_echo_matches_raises() -> None:
    rng = np.random.default_rng(0)
    kspace = rng.normal(size=(2, 8, 8)) + 0j
    with pytest.raises(ValueError, match="matches no image volume"):
        osi.echo_order(kspace, rng.random((8, 8, 2)))


def test_main_writes_one_manifest_per_scan(tmp_path: Path, monkeypatch) -> None:
    _tree(tmp_path / "src")
    monkeypatch.setattr(osi, "SCANS", {"t2": osi.SCANS["t2"]})
    out = ["--out", str(tmp_path / "out"), "--manifests", str(tmp_path / "m")]
    osi.main(["--source", str(tmp_path / "src"), *out])
    [record] = json.loads((tmp_path / "m/osi2one_t2.json").read_text())
    assert record["subject_id"] == "osi2one_t2" and len(record["input_paths"]) == 4
