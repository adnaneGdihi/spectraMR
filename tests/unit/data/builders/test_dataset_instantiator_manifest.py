"""Integration: bart/ismrmrd/oracle dispatchers honour ``index_path`` (Mechanism A).

Proves the loader builds its index from the manifest (not the disk glob) when
``index_path`` is set, by pointing ``data_root`` at a NONEXISTENT directory — the
glob path would raise ``FileNotFoundError``; the manifest path ignores
``data_root`` and uses the manifest's embedded one, so success proves the branch.
Also proves the back-compat glob path is unchanged when ``index_path`` is absent.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spectramr.config.schemas.data import BartConfigSchema
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from tests.utils.data_config_stub import DataConfigStub
from tests.utils.manifest_v1 import build_profile_manifest


def _write_bart(directory: Path, name: str, arr: np.ndarray):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{name}.hdr").write_text(
        "# Dimensions\n" + " ".join(str(d) for d in arr.shape) + "\n"
    )
    arr.astype(np.complex64).flatten(order="F").tofile(directory / f"{name}.cfl")


def _manifest(path: Path, data_root: Path) -> Path:
    """The crate's v1 manifest of the BART tree at ``data_root`` (profile ``bart_cfl``)."""
    return build_profile_manifest(data_root, "bart_cfl", path)


def test_bart_dispatch_uses_manifest_when_index_path_set(tmp_path: Path):
    root = tmp_path / "raw"
    arr = np.ones((4, 4, 1), dtype=np.complex64)
    _write_bart(root, "scanA", arr)
    _write_bart(root, "scanB", arr)
    mf = tmp_path / "demo.json"
    _manifest(mf, root)

    cfg = DataConfigStub(
        dataset_type="bart_kspace",
        bart=BartConfigSchema(
            enabled=True, sampling="cartesian", bart_dim_map={"readout": 0, "phase": 1, "coil": 2}
        ),
        data_root=str(tmp_path / "does_not_exist"),  # glob path would raise here
        validation_split=0.5,
        index_path=str(mf),
    )

    train, val = DatasetInstantiator._create_bart_dataset(cfg, None, None)

    assert len(train) + len(val) == 2  # both records came from the manifest


def test_bart_dispatch_glob_path_unchanged_without_index_path(tmp_path: Path):
    """Back-compat: no index_path → original data_root+glob index build."""
    root = tmp_path / "raw"
    _write_bart(root, "g1", np.ones((4, 4, 1), dtype=np.complex64))
    _write_bart(root, "g2", np.ones((4, 4, 1), dtype=np.complex64))

    cfg = DataConfigStub(
        dataset_type="bart_kspace",
        bart=BartConfigSchema(
            enabled=True, sampling="cartesian", bart_dim_map={"readout": 0, "phase": 1, "coil": 2}
        ),
        data_root=str(root),
        validation_split=0.5,
        index_path=None,
    )

    train, val = DatasetInstantiator._create_bart_dataset(cfg, None, None)
    assert len(train) + len(val) == 2


def test_bart_dispatch_unpopulated_manifest_raises(tmp_path: Path):
    """A manifest that yields no record must fail loud, not silently build nothing.

    The crate refuses to write a manifest of an empty tree, so the empty index comes from a
    ``file_pattern`` no record matches.
    """
    root = tmp_path / "raw"
    _write_bart(root, "scanA", np.ones((4, 4, 1), dtype=np.complex64))
    mf = _manifest(tmp_path / "demo.json", root)
    cfg = DataConfigStub(
        dataset_type="bart_kspace",
        bart=BartConfigSchema(
            enabled=True,
            bart_dim_map={"readout": 0, "phase": 1, "coil": 2},
            file_pattern="no_such_scan",
        ),
        data_root=str(tmp_path / "x"),
        validation_split=0.5,
        index_path=str(mf),
    )
    with pytest.raises(FileNotFoundError):
        DatasetInstantiator._create_bart_dataset(cfg, None, None)
