"""Shape/dtype audit of preprocessing variants (:mod:`spectramr.data.inspect.shape_audit`).

The manifest is written by the real producer (``generate_variant_manifests.py``) and checked
through the real entry point (``audit_dataset_layout.py --shapes``), on tiny synthetic files.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from spectramr.data.inspect.shape_audit import (
    audit_variant_manifest,
    declare_headers,
    format_shape_report,
)
from tests.utils import h5_fixture as h5fx
from tests.utils.nibabel_oracle import nib

REPO = Path(__file__).resolve().parents[4]


def _script(relpath: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(Path(relpath).stem, REPO / relpath)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_h5(path: Path, slices: int = 3, dtype: type = np.complex64) -> None:
    with h5fx.File(path, "w") as f:
        f["kspace"] = np.zeros((slices, 4, 8, 8), dtype=dtype)
        f["reconstruction_rss"] = np.zeros((slices, 8, 8), dtype=np.float32)


def _write_nii(path: Path, shape: tuple[int, ...] = (6, 5, 4), dtype: type = np.int16) -> None:
    nib.save(nib.Nifti1Image(np.zeros(shape, dtype=dtype), np.eye(4)), str(path))


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    """``<x>_image/`` with an H5 k-space variant, a NIfTI variant and a JSON statistics file."""
    root = tmp_path / "toy_image"
    for sub in ("kspace", "nifti_reconstructed", "statistics"):
        (root / sub).mkdir(parents=True)
    _write_h5(root / "kspace" / "vol0.h5")
    _write_nii(root / "nifti_reconstructed" / "vol0.nii.gz")
    (root / "statistics" / "vol0.json").write_text("{}")
    return root


def _produce(root: Path) -> Path:
    gen = _script("scripts/preprocessing/generate_variant_manifests.py")
    generator = gen.MultiVariantManifestGenerator(root.parent)
    manifest_path = root / "manifests" / "dataset_manifest.json"
    generator.save_manifest(generator.generate_manifest(root), manifest_path)
    return manifest_path


def _audit_cli(*argv: str) -> int:
    return int(_script("scripts/data/audit_dataset_layout.py").main(list(argv)))


def _fail_messages(manifest_path: Path) -> list[str]:
    return [f.message for f in audit_variant_manifest(manifest_path).failures]


@pytest.mark.differential
def test_matching_variants_pass_through_the_entry_point(dataset: Path, capsys) -> None:
    manifest_path = _produce(dataset)
    declared = json.loads(manifest_path.read_text())["variants"]["kspace"]["file_headers"]
    assert declared["vol0.h5"]["arrays"] == [
        {"key": "kspace", "shape": [3, 4, 8, 8], "dtype": "complex64"},
        {"key": "reconstruction_rss", "shape": [3, 8, 8], "dtype": "float32"},
    ]
    assert _audit_cli("--shapes", str(manifest_path)) == 0
    out = capsys.readouterr().out
    assert "2 ok, 1 not applicable, 0 failed" in out
    assert "N/A   [statistics]" in out and "vol0.json" in out


@pytest.mark.differential
def test_wrong_shape_fails_naming_the_file(dataset: Path) -> None:
    manifest_path = _produce(dataset)
    _write_nii(dataset / "nifti_reconstructed" / "vol0.nii.gz", shape=(6, 5, 7))
    (msg,) = _fail_messages(manifest_path)
    assert "vol0.nii.gz" in msg and "shape (6, 5, 7), manifest declares (6, 5, 4)" in msg
    assert _audit_cli("--shapes", str(manifest_path)) == 1


@pytest.mark.differential
def test_wrong_dtype_fails_naming_the_file(dataset: Path) -> None:
    manifest_path = _produce(dataset)
    (dataset / "kspace" / "vol0.h5").unlink()
    _write_h5(dataset / "kspace" / "vol0.h5", dtype=np.complex128)
    (msg,) = _fail_messages(manifest_path)
    assert "vol0.h5" in msg and "'kspace' dtype complex128, manifest declares complex64" in msg


@pytest.mark.differential
def test_unreadable_file_fails_naming_the_file(dataset: Path) -> None:
    manifest_path = _produce(dataset)
    (dataset / "kspace" / "vol0.h5").write_bytes(b"not an hdf5 file" * 8)
    (msg,) = _fail_messages(manifest_path)
    assert "vol0.h5" in msg and "unreadable (OSError" in msg


@pytest.mark.differential
def test_a_file_unreadable_at_production_is_recorded_and_fails(dataset: Path) -> None:
    (dataset / "kspace" / "bad.h5").write_bytes(b"garbage" * 8)
    manifest_path = _produce(dataset)
    (msg,) = _fail_messages(manifest_path)
    assert "bad.h5" in msg and "manifest records it unreadable" in msg


@pytest.mark.differential
def test_undeclared_variant_fails_naming_the_directory(dataset: Path) -> None:
    manifest_path = _produce(dataset)
    manifest = json.loads(manifest_path.read_text())
    del manifest["variants"]["kspace"]["file_headers"]  # a manifest_version 2.0 variant
    manifest_path.write_text(json.dumps(manifest))
    (msg,) = _fail_messages(manifest_path)
    assert str(dataset / "kspace") in msg and "declares no shapes or dtypes" in msg


@pytest.mark.differential
def test_undeclared_and_missing_files_fail_naming_the_file(dataset: Path) -> None:
    manifest_path = _produce(dataset)
    _write_nii(dataset / "nifti_reconstructed" / "late.nii.gz")
    (dataset / "kspace" / "vol0.h5").unlink()
    messages = _fail_messages(manifest_path)
    assert any("late.nii.gz: on disk but not declared" in m for m in messages)
    assert any("vol0.h5: declared in the manifest but missing on disk" in m for m in messages)


@pytest.mark.differential
def test_a_dropped_h5_key_fails(dataset: Path) -> None:
    manifest_path = _produce(dataset)
    with h5fx.File(dataset / "kspace" / "vol0.h5", "a") as f:
        del f["reconstruction_rss"]
    (msg,) = _fail_messages(manifest_path)
    assert "array 'reconstruction_rss' declared but not in the file" in msg


@pytest.mark.differential
def test_headers_do_not_decode_voxels(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "v.nii.gz"
    _write_nii(path)
    monkeypatch.setattr(
        nib.arrayproxy.ArrayProxy,
        "_get_unscaled",
        lambda *a, **k: pytest.fail("voxels decoded"),
    )
    assert declare_headers(path)["arrays"] == [{"key": None, "shape": [6, 5, 4], "dtype": "int16"}]


@pytest.mark.differential
def test_report_counts_every_status(dataset: Path) -> None:
    manifest_path = _produce(dataset)
    (dataset / "kspace" / "vol0.h5").write_bytes(b"x" * 64)
    text = format_shape_report([audit_variant_manifest(manifest_path)])
    assert text.splitlines()[-1].endswith("1 ok, 1 not applicable, 1 failed across 1 manifest(s)")


def test_entry_point_needs_a_snapshot_or_manifests() -> None:
    with pytest.raises(SystemExit):
        _audit_cli()


@pytest.mark.differential
def test_a_variant_on_disk_but_absent_from_the_manifest_fails(dataset: Path) -> None:
    manifest_path = _produce(dataset)
    (dataset / "normalized").mkdir()
    _write_nii(dataset / "normalized" / "vol0.nii.gz")
    (msg,) = _fail_messages(manifest_path)
    assert str(dataset / "normalized") in msg and "variant on disk, not in manifest" in msg


@pytest.mark.differential
def test_unscanned_directories_are_reported_not_skipped(dataset: Path) -> None:
    (dataset / "kspace" / "nested").mkdir()
    manifest_path = _produce(dataset)
    (dataset / "scratch").mkdir()
    report = audit_variant_manifest(manifest_path)
    na = [f.message for f in report.findings if f.status == "n/a"]
    assert any("nested: subdirectory, not scanned" in m for m in na)
    assert any("scratch: not a scanned variant" in m for m in na)
    assert not report.failures
