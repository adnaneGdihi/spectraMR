"""Per route family: under ``node_local`` the built dataset reads paths under the staging root.

Each test builds a real route through ``DatasetInstantiator`` on tiny synthetic files (NIfTI via
nibabel, HDF5 via h5py, NumPy slices) with ``tmp_path`` as the staging root, and asserts the
dataset holds the staged copy. The ``off`` twin asserts the same route reads in place.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.staging import routes as sr
from tests.unit.data.plane_spec._settings import make_settings
from tests.utils import h5_fixture as h5fx
from tests.utils.data_config_stub import DataConfigStub
from tests.utils.plane_datasets import stub_dataset


def _stage(root: Path, mode: str = "node_local") -> SimpleNamespace:
    return SimpleNamespace(
        mode=mode,
        when="before",
        root=str(root),
        min_free_gb=0.0,
        when_full="raise",
        threads=2,
        max_tree_gb=200.0,
    )


def _cfg(dataset_type: str, staging: SimpleNamespace, **kw) -> DataConfigStub:
    cfg = DataConfigStub(dataset_type=dataset_type, **kw)
    cfg.staging = staging
    return cfg


def _nifti(path: Path, value: float = 1.0) -> Path:
    from tests.utils import nifti_fixture as nii
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.full((4, 4, 2), value, dtype=np.float32)
    nii.save(nii.Nifti1Image(data, np.eye(4)), str(path))
    return path


def _coil_map_file(root: Path, file_id: str) -> None:
    import torch

    from spectramr.data.m4raw.coil_maps import MAP_FORMAT_VERSION, map_path, save_coil_maps
    from spectramr.infrastructure.physics.scan_coil_calibration import DEFAULT_CALIBRATION

    keys = ("acs_size", "kernel_size", "eigen_threshold")
    meta: dict[str, object] = {"format_version": MAP_FORMAT_VERSION, "recipe": "all_reps_mean"}
    meta |= {k: DEFAULT_CALIBRATION[k] for k in keys}
    save_coil_maps(map_path(root, file_id), torch.ones(2, 4, 8, 8, dtype=torch.complex64), meta)


def _under(path: str, root: Path) -> bool:
    return Path(path).is_file() and root in Path(path).parents


def test_nifti_paired_family_reads_staged_copies(tmp_path: Path) -> None:
    src_in, src_tg = (
        _nifti(tmp_path / "in" / "s1_ulf.nii.gz"),
        _nifti(tmp_path / "in" / "s1_hf.nii.gz"),
    )
    stage_root = tmp_path / "stage"
    index = [{"primary_path": str(src_in), "target_path": str(src_tg), "subject_id": "s1"}]
    cfg = _cfg("nifti_paired", _stage(stage_root))
    train_ds, _ = DatasetInstantiator.create_datasets(
        cfg, index, index, train_transforms=None, val_transforms=None, seed_plan=SeedPlan(master=0)
    )
    rec = train_ds.index[0]
    assert _under(rec["primary_path"], stage_root) and _under(rec["target_path"], stage_root)
    assert rec["primary_path"] != str(src_in)
    assert len(list(stage_root.rglob("*.nii.gz"))) == 2


def test_nifti_paired_family_off_reads_in_place(tmp_path: Path) -> None:
    src = _nifti(tmp_path / "in" / "s1_ulf.nii.gz")
    tgt = _nifti(tmp_path / "in" / "s1_hf.nii.gz")
    index = [{"primary_path": str(src), "target_path": str(tgt), "subject_id": "s1"}]
    cfg = _cfg("nifti_paired", _stage(tmp_path / "stage", mode="off"))
    train_ds, _ = DatasetInstantiator.create_datasets(
        cfg, index, index, train_transforms=None, val_transforms=None, seed_plan=SeedPlan(master=0)
    )
    assert train_ds.index[0]["primary_path"] == str(src)
    assert not (tmp_path / "stage").exists()


def test_kspace_h5_family_reads_staged_copies(tmp_path: Path) -> None:
    h5 = tmp_path / "in" / "file_1.h5"
    h5.parent.mkdir(parents=True)
    with h5fx.File(h5, "w") as f:
        f.create_dataset("kspace", data=np.zeros((2, 4, 4), dtype=np.complex64))
    stage_root = tmp_path / "stage"
    index = [{"primary_path": str(h5), "file_id": "file_1"}]
    cfg = _cfg("kspace", _stage(stage_root))
    train_ds, _ = DatasetInstantiator.create_datasets(
        cfg, index, index, train_transforms=None, val_transforms=None, seed_plan=SeedPlan(master=0)
    )
    assert _under(train_ds.index[0]["primary_path"], stage_root)


def test_a_validation_only_m4raw_build_copies_no_training_file(tmp_path: Path) -> None:
    from spectramr.data.builders.dataset_routes import BuildSides

    split = []
    maps = tmp_path / "maps"
    maps.mkdir()
    for patient in ("2022061001", "2022061002"):
        h5 = tmp_path / "in" / f"{patient}_T101.h5"
        h5.parent.mkdir(exist_ok=True)
        with h5fx.File(h5, "w") as f:
            f.create_dataset("kspace", data=np.zeros((2, 4, 8, 8), dtype=np.complex64))
        _coil_map_file(maps, h5.stem)
        split.append([{"primary_path": str(h5), "file_id": h5.stem}])
    stage_root = tmp_path / "stage"
    data = make_settings(data__dataset_type="m4raw").data
    staging = data.staging.model_copy(
        update={"mode": "node_local", "root": str(stage_root), "min_free_gb": 0.0}
    )
    cfg = data.model_copy(
        update={
            "staging": staging,
            "coil_maps_root": str(maps),
            "pairing": data.pairing.model_copy(update={"single_contrast": True}),
            "processing": data.processing.model_copy(update={"enable_kspace_normalization": False}),
        }
    )
    train_ds, val_ds = DatasetInstantiator.create_datasets(
        cfg,
        train_index=split[0],
        val_index=split[1],
        train_transforms=None,
        val_transforms=None,
        seed_plan=SeedPlan(master=0),
        sides=BuildSides.VAL,
    )
    assert train_ds is None
    assert _under(getattr(val_ds, "index")[0]["paths"][0], stage_root)  # noqa: B009
    copied = {p.name for p in stage_root.rglob("*") if p.suffix in (".h5", ".pt")}
    assert copied == {"2022061002_T101.h5", "2022061002_T1.pt"}


def test_npy_slice_family_reads_the_staged_directory(tmp_path: Path) -> None:
    root = tmp_path / "slices"
    (root / "train").mkdir(parents=True)
    (root / "val").mkdir()
    for split in ("train", "val"):
        np.save(root / split / "x.npy", np.zeros((2, 4, 4), dtype=np.float32))
    stage_root = tmp_path / "stage"
    cfg = _cfg("npy_slice", _stage(stage_root))
    cfg.source = cfg.source.model_copy(update={"root": str(root)})
    train_ds, _ = DatasetInstantiator.create_datasets(
        cfg, [], [], train_transforms=None, val_transforms=None, seed_plan=SeedPlan(master=0)
    )
    assert stage_root in Path(train_ds.data_dir).parents
    assert (Path(train_ds.data_dir) / "x.npy").is_file()


@pytest.mark.parametrize("dataset_type", ["synthetic"])
def test_no_file_route_builds_under_node_local_without_copying(
    dataset_type: str, tmp_path: Path
) -> None:
    stage_root = tmp_path / "stage"
    cfg = _cfg(dataset_type, _stage(stage_root))
    assert sr.staging_refusal(cfg) is None
    DatasetInstantiator.create_datasets(cfg, [], [], train_transforms=None, val_transforms=None, seed_plan=SeedPlan(master=0))
    assert not stage_root.exists()


def _nominal_layout(root: Path) -> None:
    """One directory per scan, as the nominal glob requires: exactly one sibling per measured file."""
    for scan in ("scan_a", "scan_b"):
        (root / scan).mkdir(parents=True)
        (root / scan / f"{scan}.mrd").write_bytes(b"m")
        (root / scan / f"{scan}_nominal.mrd").write_bytes(b"n")


def test_ismrmrd_family_copies_each_measured_file_with_its_nominal(
    tmp_path: Path, monkeypatch
) -> None:
    from spectramr.config.schemas.data import IsmrmrdConfigSchema
    from spectramr.data.index.file_lookup import resolve_nominal_file

    root = tmp_path / "raw"
    _nominal_layout(root)
    stage_root = tmp_path / "stage"
    cfg = _cfg("ismrmrd_kspace", _stage(stage_root))
    cfg.source = cfg.source.model_copy(update={"root": str(root)})
    cfg.ismrmrd = IsmrmrdConfigSchema(
        enabled=True, emit_paired_trajectory=True, nominal_file_glob="*nominal*"
    )
    class Recorder:
        def __init__(self, index, **kwargs) -> None:
            self.index = index

        def __len__(self) -> int:
            return len(self.index)

    stub_dataset(monkeypatch, "IsmrmrdKspaceDataset", Recorder)
    train_ds, val_ds = DatasetInstantiator.create_datasets(cfg, [], [], None, None, seed_plan=SeedPlan(master=0))
    paths = list(train_ds.index) + list(val_ds.index)
    assert len(paths) == 2
    for path in paths:
        assert stage_root in Path(path).parents
        assert Path(resolve_nominal_file(path, "*nominal*")).is_file()


def test_ismrmrd_ambiguous_nominal_is_refused_before_any_copy(tmp_path: Path) -> None:
    """Two nominal files beside one measured file raise, as they do in place; nothing is copied."""
    from spectramr.config.schemas.data import IsmrmrdConfigSchema

    raw = tmp_path / "raw"
    (raw / "scan_a").mkdir(parents=True)
    (raw / "scan_a" / "scan_a.mrd").write_bytes(b"m")
    (raw / "scan_a" / "scan_a_nominal_1.mrd").write_bytes(b"n")
    (raw / "scan_a" / "scan_a_nominal_2.mrd").write_bytes(b"n")
    (raw / "scan_b").mkdir()
    (raw / "scan_b" / "scan_b.mrd").write_bytes(b"m")
    (raw / "scan_b" / "scan_b_nominal.mrd").write_bytes(b"n")
    stage_root = tmp_path / "stage"
    cfg = _cfg("ismrmrd_kspace", _stage(stage_root))
    cfg.source = cfg.source.model_copy(update={"root": str(raw)})
    cfg.ismrmrd = IsmrmrdConfigSchema(
        enabled=True, emit_paired_trajectory=True, nominal_file_glob="*nominal*"
    )
    with pytest.raises(FileNotFoundError, match="expected exactly one"):
        DatasetInstantiator.create_datasets(cfg, [], [], None, None, seed_plan=SeedPlan(master=0))
    assert not stage_root.exists()


def test_preprocessed_family_hands_the_staged_tree_to_the_dataset(
    tmp_path: Path, monkeypatch
) -> None:

    seen: list[str] = []

    class Recorder:
        def __init__(self, **kwargs) -> None:
            seen.append(kwargs["output_dir"])

        def __len__(self) -> int:
            return 0

    stub_dataset(monkeypatch, "PreprocessedMRIDataset", Recorder)
    root = tmp_path / "x_image"
    (root / "nifti_reconstructed").mkdir(parents=True)
    (root / "nifti_reconstructed" / "s1.nii").write_bytes(b"x")
    stage_root = tmp_path / "stage"
    cfg = _cfg("preprocessed", _stage(stage_root))
    cfg.source = cfg.source.model_copy(update={"preprocessing_dir": str(root)})
    DatasetInstantiator.create_datasets(cfg, [], [], None, None, seed_plan=SeedPlan(master=0))
    assert len(seen) == 2
    for out in seen:
        assert stage_root in Path(out).parents
        assert (Path(out) / "nifti_reconstructed" / "s1.nii").is_file()
