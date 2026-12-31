"""Unit tests for the per-route staging table (``spectramr.data.staging.routes``).

Every dispatchable route has an entry, the helpers copy only under ``node_local``, and a route
that cannot stage its files is refused at build. The planted cases at the bottom turn the
completeness rule red by construction: a new registry name and an unstaged route each raise.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from spectramr.core import native_extension
from spectramr.data.builders.dataset_instantiator import DatasetInstantiator
from spectramr.data.builders.dataset_routes import DATASET_REGISTRY, DatasetCreator
from spectramr.data.staging import dirs as sd
from spectramr.data.staging import routes as sr
from tests.utils.data_config_stub import DataConfigStub

RESIDUAL_ROUTES = ("image_folder", "kspace")


def _stage_cfg(root: Path, mode: str = "node_local") -> SimpleNamespace:
    return SimpleNamespace(
        mode=mode,
        when="before",
        root=str(root),
        min_free_gb=0.0,
        when_full="raise",
        threads=2,
        max_tree_gb=200.0,
    )


def _data(dataset_type: str, mode: str = "node_local", when: str = "before", **kw) -> DataConfigStub:
    cfg = DataConfigStub(dataset_type=dataset_type, index_path=kw.pop("index_path", None))
    cfg.staging = SimpleNamespace(mode=mode, when=when, root="/unused", min_free_gb=0.0)
    return cfg


def _nifti(path: Path) -> Path:
    import numpy as np

    from tests.utils import nifti_fixture as nii

    path.parent.mkdir(parents=True, exist_ok=True)
    nii.save(nii.Nifti1Image(np.ones((4, 4, 2), dtype=np.float32), np.eye(4)), str(path))
    return path


def test_every_dispatchable_route_has_an_entry() -> None:
    DatasetInstantiator._ensure_registered()
    routes = set(DATASET_REGISTRY) | set(RESIDUAL_ROUTES)
    missing = sorted(routes - set(sr.ROUTE_STAGING))
    assert missing == [], f"routes with no staging entry: {missing}"


def test_no_file_routes_are_declared_not_skipped() -> None:
    no_files = {k for k, v in sr.ROUTE_STAGING.items() if isinstance(v, sr.NoFiles)}
    assert no_files == {"synthetic", "pde_synthetic", "flow_synthetic", "scanner_twin"}


def test_stage_records_off_returns_records_unchanged_without_copying(
    tmp_path: Path, monkeypatch
) -> None:
    def boom(*a, **k):
        raise AssertionError("mode off must not copy")

    monkeypatch.setattr(sr, "stage_sources", boom)
    src = _nifti(tmp_path / "in" / "a.nii.gz")
    recs = [{"primary_path": str(src)}]
    (out,) = sr.stage_records(_stage_cfg(tmp_path, mode="off"), "nifti", recs)
    assert out == recs


def test_stage_records_copies_declared_keys_only_and_reports(tmp_path: Path) -> None:
    src = _nifti(tmp_path / "in" / "a.nii.gz")
    other = tmp_path / "in" / "undeclared.txt"
    other.write_text("x")
    recs = [{"primary_path": str(src), "file_id": str(other)}]
    (out,) = sr.stage_records(_stage_cfg(tmp_path / "stage"), "nifti", recs)
    staged = Path(out[0]["primary_path"])
    assert staged.is_file() and (tmp_path / "stage") in staged.parents
    assert out[0]["file_id"] == str(other), "undeclared fields are left alone"
    assert recs[0]["primary_path"] == str(src), "input records are not edited in place"


def test_stage_records_leaves_an_unbuilt_split_in_place(tmp_path: Path) -> None:
    train, val = (_nifti(tmp_path / "in" / f"{n}.nii.gz") for n in ("train", "val"))
    stage = tmp_path / "stage"
    out = sr.stage_records(
        _stage_cfg(stage),
        "nifti",
        [{"primary_path": str(train)}],
        [{"primary_path": str(val)}],
        built=(False, True),
    )
    assert out[0] == [{"primary_path": str(train)}]
    assert stage in Path(out[1][0]["primary_path"]).parents
    assert [p.name for p in stage.rglob("*.nii.gz")] == ["val.nii.gz"]


def test_stage_roots_mirrors_a_tree_and_keeps_the_layout(tmp_path: Path) -> None:
    root = tmp_path / "data"
    (root / "train" / "s1").mkdir(parents=True)
    (root / "train" / "s1" / "a.npy").write_bytes(b"abc")
    (staged,) = sd.stage_roots(_stage_cfg(tmp_path / "stage"), "npy_slice", [root])
    assert (Path(staged) / "train" / "s1" / "a.npy").read_bytes() == b"abc"
    assert (tmp_path / "stage") in Path(staged).parents


def test_stage_roots_names_copies_only_listed_children(tmp_path: Path) -> None:
    root = tmp_path / "maps"
    root.mkdir()
    (root / "keep.pt").write_bytes(b"k")
    (root / "skip.pt").write_bytes(b"s")
    (staged,) = sd.stage_roots(
        _stage_cfg(tmp_path / "stage"), "m4raw", [root], names={"keep.pt", "absent.pt"}
    )
    assert (Path(staged) / "keep.pt").is_file()
    assert not (Path(staged) / "skip.pt").exists()
    assert not (Path(staged) / "absent.pt").exists(), "an absent name stays absent"


def test_stage_stems_copies_the_cfl_hdr_pair(tmp_path: Path) -> None:
    base = tmp_path / "bart" / "vol"
    base.parent.mkdir()
    (tmp_path / "bart" / "vol.cfl").write_bytes(b"c")
    (tmp_path / "bart" / "vol.hdr").write_bytes(b"h")
    (out,) = sd.stage_stems(_stage_cfg(tmp_path / "stage"), "bart_kspace", [str(base)])
    assert Path(out[0] + ".cfl").read_bytes() == b"c"
    assert Path(out[0] + ".hdr").read_bytes() == b"h"


def test_route_for_resolves_residual_kspace_image_and_folder(tmp_path: Path) -> None:
    assert sr.route_for(_data("kspace")) == "kspace"
    assert sr.route_for(_data("image", index_path="idx.json")) == "kspace"
    assert sr.route_for(_data("image")) == "image_folder"
    assert sr.route_for(_data("cine")) == "cine"


def test_route_for_refuses_an_unknown_type_naming_the_known_ones() -> None:
    with pytest.raises(ValueError, match=r"not recognised.*kspace"):
        sr.route_for(_data("unknown_xyz"))


def test_refusal_is_none_when_off_for_any_route() -> None:
    assert sr.staging_refusal(_data("preprocessed", mode="off")) is None
    assert sr.staging_refusal(_data("synthetic")) is None


def test_during_is_refused_when_the_extension_lacks_staged_copies(monkeypatch) -> None:
    monkeypatch.setattr(native_extension, "spectramr_io", ModuleType("spectramr_io"))
    message = sr.staging_refusal(_data("m4raw", when="during"))
    assert message is not None and "staged_register" in message and "when: before" in message
    assert sr.staging_refusal(_data("m4raw")) is None
    assert sr.staging_refusal(_data("synthetic", when="during")) is None


def test_refusal_names_an_unstaged_route(monkeypatch) -> None:
    monkeypatch.setitem(sr.ROUTE_STAGING, "preprocessed", sr.Unstaged("planted"))
    message = sr.staging_refusal(_data("preprocessed"))
    assert message is not None and "'preprocessed'" in message and "not staged" in message


def test_planted_unregistered_route_is_refused_at_build(monkeypatch) -> None:
    """A registry name with no staging entry raises before its creator runs."""

    def creator(*a, **k):
        raise AssertionError("the creator must not run under node_local")

    monkeypatch.setitem(
        DATASET_REGISTRY, "planted_route", DatasetCreator("planted_route", creator, indexed=False)
    )
    with pytest.raises(ValueError, match="planted_route"):
        DatasetInstantiator.create_datasets(
            _data("planted_route"),
            train_index=[],
            val_index=[],
            train_transforms=None,
            val_transforms=None,
        )


def test_planted_unstaged_route_is_refused_at_build(monkeypatch) -> None:
    monkeypatch.setitem(sr.ROUTE_STAGING, "preprocessed", sr.Unstaged("planted"))
    with pytest.raises(ValueError, match="not staged"):
        DatasetInstantiator.create_datasets(
            _data("preprocessed"),
            train_index=[],
            val_index=[],
            train_transforms=None,
            val_transforms=None,
        )


def test_stage_paths_copies_the_companion_resolved_in_place(tmp_path: Path) -> None:
    measured = tmp_path / "in" / "a.mrd"
    measured.parent.mkdir(parents=True)
    measured.write_bytes(b"a")
    nominal = tmp_path / "in" / "a_nominal.mrd"
    nominal.write_bytes(b"n")
    [[out]] = sd.stage_paths(
        _stage_cfg(tmp_path / "stage"),
        "ismrmrd_kspace",
        [str(measured)],
        companion=lambda p: [str(nominal)],
    )
    assert Path(out).read_bytes() == b"a"
    assert (Path(out).parent / "a_nominal.mrd").read_bytes() == b"n"


def test_stage_paths_off_never_calls_the_companion(tmp_path: Path) -> None:
    def boom(p):
        raise AssertionError("mode off must not resolve companions")

    assert sd.stage_paths(
        _stage_cfg(tmp_path, mode="off"), "ismrmrd_kspace", ["/x/a.mrd"], companion=boom
    ) == [["/x/a.mrd"]]


def test_stage_roots_nested_tree_keeps_every_file_side_by_side(tmp_path: Path) -> None:
    """Regression: a nested root must stage every member into one tree, not only the first."""
    root = tmp_path / "data"
    for name in ("s1/a.npy", "s1/b.npy", "s2/c.npy"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(name.encode())
    (staged,) = sd.stage_roots(_stage_cfg(tmp_path / "stage"), "npy_slice", [root])
    for name in ("s1/a.npy", "s1/b.npy", "s2/c.npy"):
        assert (Path(staged) / name).read_bytes() == name.encode()


def test_stage_roots_names_keeps_all_named_members_together(tmp_path: Path) -> None:
    root = tmp_path / "maps"
    root.mkdir()
    for name in ("x.pt", "y.pt", "z.pt"):
        (root / name).write_bytes(name.encode())
    (staged,) = sd.stage_roots(
        _stage_cfg(tmp_path / "stage"), "m4raw", [root], names={"x.pt", "y.pt"}
    )
    assert (Path(staged) / "x.pt").is_file() and (Path(staged) / "y.pt").is_file()
    assert not (Path(staged) / "z.pt").exists()


def test_stage_stems_header_and_data_sit_side_by_side_across_directories(tmp_path: Path) -> None:
    for scan in ("s1", "s2"):
        (tmp_path / "bart" / scan).mkdir(parents=True)
        (tmp_path / "bart" / scan / "vol.cfl").write_bytes(scan.encode())
        (tmp_path / "bart" / scan / "vol.hdr").write_bytes(b"h")
    stems = [str(tmp_path / "bart" / s / "vol") for s in ("s1", "s2")]
    out = sd.stage_stems(_stage_cfg(tmp_path / "stage"), "bart_kspace", stems)[0]
    for stem in out:
        assert Path(stem + ".cfl").read_bytes() in (b"s1", b"s2")
        assert Path(stem + ".hdr").is_file(), "the header must sit beside its data"


def test_a_tree_over_max_tree_gb_raises_before_any_copy(tmp_path: Path) -> None:
    root = tmp_path / "big"
    root.mkdir()
    (root / "a.bin").write_bytes(b"x" * 2000)
    cfg = _stage_cfg(tmp_path / "stage")
    cfg.max_tree_gb = 1e-6  # 1 KB cap, file is 2 KB
    with pytest.raises(ValueError, match="max_tree_gb"):
        sd.stage_roots(cfg, "npy_slice", [root])
    assert not (tmp_path / "stage").exists()


def test_the_retired_manifest_roles_route_is_refused_by_name() -> None:
    from types import SimpleNamespace

    data = SimpleNamespace(
        dataset_type="kspace",
        manifest_roles=SimpleNamespace(inputs=[{"manifest": "m.pkl"}]),
    )
    assert sr.has_manifest_roles(data)
    with pytest.raises(ValueError, match="manifest_roles"):
        sr.route_for(data)
