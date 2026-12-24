"""The coil-map store (``data.coil_maps_root``) on the plane: the ``maps`` tensor read in Rust,
the owner's file checks once per file. Per route (M4Raw ``_attach_coil_maps``, fastMRI
``attach_store_maps``) the items match the owner bitwise on files the owner's ``save_coil_maps``
wrote; every mismatch the owner refuses is refused with its text; ``missing='estimate'`` raises by
name; the loader's thread count changes nothing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.data.m4raw.coil_map_source import CoilMapSource
from spectramr.data.m4raw.coil_maps import MAP_FORMAT_VERSION, save_coil_maps
from spectramr.data.precision import PrecisionPlan, configure_precision
from spectramr.infrastructure.physics.scan_coil_calibration import DEFAULT_CALIBRATION
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.datasets.test_m4raw import GROUPS, C, H, S, W, _pair, assert_same_item
from tests.unit.data.plane.datasets.test_m4raw import files as files
from tests.unit.data.plane.datasets.test_m4raw_stores import _first_raise
from tests.unit.data.plane.datasets.test_universal import _same_batch
from tests.utils import h5_fixture as h5fx

plane_mod = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)
from spectramr.data import plane as P  # noqa: E402
from spectramr.data.encodings import read_nifti  # noqa: E402
from spectramr.data.plane._native import native  # noqa: E402
from spectramr.data.plane.datasets import universal as plane_universal  # noqa: E402
from spectramr.data.plane.image import LabelMap, ScalarImage  # noqa: E402
from spectramr.data.plane.subject import Subject  # noqa: E402

owner_mod = twin(__name__, "spectramr.data.datasets.m4raw_dataset")
universal_owner = twin(__name__, "spectramr.data.datasets.universal_dataset")

CAL = {k: DEFAULT_CALIBRATION[k] for k in ("acs_size", "kernel_size", "eigen_threshold")}


def _meta(**over) -> dict:
    meta = {"format_version": MAP_FORMAT_VERSION, "recipe": "all_reps_mean", **CAL}
    meta["source_files"] = ["a01.h5", "a02.h5"]
    return {k: v for k, v in {**meta, **over}.items() if v is not None}


def _store(root: Path, shape=(S, C, H, W), dtype=torch.complex64, **over) -> Path:
    root.mkdir(exist_ok=True)
    for i, (patient, contrast) in enumerate(GROUPS):
        g = torch.Generator().manual_seed(100 + i)
        maps = torch.randn(*shape, generator=g, dtype=dtype)
        meta = _meta(source_files=[f"{patient}_{contrast}01.h5"], **over)
        torch.save({"maps": maps, "meta": meta}, root / f"{patient}_{contrast}.pt")
    return root


def _overwrite(root: Path, maps, **over) -> None:
    torch.save({"maps": maps, "meta": _meta(**over)}, root / "1001_T1.pt")


@pytest.fixture
def root(tmp_path) -> Path:
    root = _store(tmp_path / "maps")
    g = torch.Generator().manual_seed(7)
    maps = torch.randn(S, C, H, W, generator=g, dtype=torch.complex64)
    save_coil_maps(root / "1001_T1.pt", maps, _meta(source_files=["1001_T101.h5"]))
    return root


M4 = {"coil_processing_mode": "none", "single_contrast": True}


@pytest.mark.parametrize("precision", ["single", "double"])
@pytest.mark.parametrize("sliced", [False, True])
@pytest.mark.parametrize(
    "kw", [{}, {"target_mode": "phase_aligned_mean", "emit_heldout_repetitions": True}]
)
def test_m4raw_items_match_the_owner(files, root, kw, sliced, precision):
    configure_precision(PrecisionPlan(mode=precision))
    try:
        want, got = _pair(files, coil_maps_root=root, slice_level_records=sliced, **M4, **kw)
        for i in range(len(want)):
            w, g = want[i], got[i]
            assert w["sensitivity_complex"].data.dtype == torch.complex64
            assert_same_item(g, w, exact=not kw)
            for k in ("sensitivity_complex", "sensitivity"):
                assert torch.equal(g[k].data, w[k].data), k
    finally:
        configure_precision(PrecisionPlan())


def test_a_recipe_less_file_reads_as_all_reps_mean(files, root):
    maps = torch.randn(S, C, H, W, dtype=torch.complex64)
    _overwrite(root, maps, recipe=None)
    want, got = _pair(files, coil_maps_root=root, **M4)
    assert_same_item(got[0], want[0], exact=True)


@pytest.mark.parametrize(
    "over",
    [
        {"format_version": 2},
        {"recipe": "input_repetition"},
        {"acs_size": CAL["acs_size"] + 2},
        {"kernel_size": None},
        {"eigen_threshold": 0.5},
    ],
)
def test_a_mismatched_meta_raises_the_owners_text_at_construction(files, root, over):
    _overwrite(root, torch.zeros(S, C, H, W, dtype=torch.complex64), **over)
    owner = owner_mod.M4RawRepetitionDataset(files, coil_maps_root=root, **M4)
    w = _first_raise(owner, ValueError)  # the owner checks at the group's item
    with pytest.raises(ValueError) as g:
        plane_mod.M4RawRepetitionDataset(files, coil_maps_root=root, **M4)
    assert str(g.value) == str(w)


@pytest.mark.parametrize(
    ("maps", "sliced"),
    [
        (torch.zeros(S, C, H, W), False),  # real
        (torch.zeros(C, H, W, dtype=torch.complex64), False),  # rank
        (torch.zeros(S, C + 1, H, W, dtype=torch.complex64), False),  # coils
        (torch.zeros(S + 1, C, H, W, dtype=torch.complex64), False),  # slices
        (torch.zeros(S, C, H, W + 1, dtype=torch.complex64), True),  # matrix, slice record
        (torch.zeros(2, C, H, W, dtype=torch.complex64), True),  # slice range
    ],
)
def test_a_file_that_does_not_describe_the_kspace_raises_the_owners_text(
    files,
    root,
    maps,
    sliced,
):
    _overwrite(root, maps)
    want, got = _pair(files, coil_maps_root=root, slice_level_records=sliced, **M4)
    for i in range(len(want)):
        try:
            want[i]
        except ValueError as w:
            with pytest.raises(ValueError) as g:
                got[i]
            assert str(g.value) == str(w), i
            return
    pytest.fail("the owner served every item")


def test_estimate_is_refused_by_name(files, root):
    with pytest.raises(NotImplementedError, match="coil_maps_missing='estimate'"):
        plane_mod.M4RawRepetitionDataset(
            files, coil_maps_root=root, coil_maps_missing="estimate", **M4
        )
    source = CoilMapSource(root, "estimate", CAL)
    with pytest.raises(NotImplementedError, match="coil_map_source"):
        plane_universal.UniversalMRIDataset(
            [{"primary_path": str(files[0])}], coil_map_source=source
        )


def test_the_core_refuses_a_store_without_a_file_and_unknown_options(files):
    entries = [(str(files[0]), None, "g", [("rep", str(files[0]))], [])]
    options = [
        ("use_repetitions", True),
        ("target_mode", "complex_mean"),
        ("nex_target_exclude_input", False),
        ("nex_fallback", "error"),
        ("coil_processing_mode", "none"),
        ("emit_alternate_input", False),
        ("emit_heldout_repetitions", False),
        ("emit_target_alt", False),
        ("repetition_stack", False),
        ("precision", "single"),
        ("compute", None),
        ("coil_maps", True),
    ]
    src = plane_mod.SOURCE
    bare = native.DatasetIndex(src.kind, entries, src.options(options))
    with pytest.raises(ValueError, match="declares no file"):
        bare.get(0, ScalarImage, Subject, read_nifti, lambda notes: None, LabelMap)
    with pytest.raises(ValueError, match="bogus"):
        native.DatasetIndex(src.kind, entries, src.options([*options, ("bogus", 1)]))


def test_the_loaders_thread_count_changes_nothing(files, root):
    _, got = _pair(files, coil_maps_root=root, slice_level_records=True, **M4)
    runs = [list(P.SubjectsLoader(got, batch_size=3, num_workers=w)) for w in (0, 1, 4)]
    for other in runs[1:]:
        for x, y in zip(runs[0], other, strict=True):
            _same_batch(x, y)


# fastMRI layout on M4Raw-named files: ``attach_store_maps`` keys the store on the file id.
def _fastmri_files(tmp_path) -> list[str]:
    out = []
    for i, (patient, contrast) in enumerate(GROUPS):
        g = np.random.default_rng(i)
        k = (g.standard_normal((S, C, H, W)) + 1j * g.standard_normal((S, C, H, W))).astype(
            np.complex64
        )
        path = tmp_path / f"{patient}_{contrast}01.h5"
        with h5fx.File(path, "w") as f:
            f["kspace"] = k
        out.append(str(path))
    return out


def _records(paths, sliced):
    base = [{"primary_path": p, "file_id": Path(p).stem} for p in paths]
    return [dict(b, slice_index=s) for b in base for s in range(S)] if sliced else base


def _universal(paths, root, sliced, mode):
    kw = {"coil_processing_mode": mode, "load_sensitivity": False}
    owner = universal_owner.UniversalMRIDataset(
        _records(paths, sliced), coil_map_source=CoilMapSource.declared(root, "raise"), **kw
    )
    plane = plane_universal.UniversalMRIDataset(
        _records(paths, sliced), coil_map_source=CoilMapSource.declared(root, "raise"), **kw
    )
    return owner, plane


@pytest.mark.parametrize("sliced", [False, True])
@pytest.mark.parametrize("mode", ["none", "flatten"])
def test_fastmri_items_match_the_owner(tmp_path, root, sliced, mode):
    owner, plane = _universal(_fastmri_files(tmp_path), root, sliced, mode)
    for i in range(len(owner)):
        w, g = owner[i], plane[i]
        assert w["coil_maps_include_record"] in ("yes", "no")
        assert_same_item(g, w, exact=True)


@pytest.mark.parametrize("mode", ["rss", "rss_image"])
def test_fastmri_combined_kspace_raises_the_owners_text(tmp_path, root, mode):
    owner, plane = _universal(_fastmri_files(tmp_path), root, True, mode)
    with pytest.raises(ValueError) as w:
        owner[0]
    with pytest.raises(ValueError) as g:
        plane[0]
    assert str(g.value) == str(w.value)


def test_fastmri_refuses_a_non_m4raw_file_id_at_construction(tmp_path, root):
    paths = _fastmri_files(tmp_path)
    records = [{"primary_path": paths[0], "file_id": "file_brain_AXT2_200_2001234"}]
    with pytest.raises(ValueError, match="not an M4Raw"):
        plane_universal.UniversalMRIDataset(
            records, coil_map_source=CoilMapSource.declared(root, "raise"), load_sensitivity=False
        )


def test_a_single_coil_scan_with_stored_maps_is_refused(tmp_path, root):
    path = tmp_path / "1001_T101.h5"
    with h5fx.File(path, "w") as f:
        f["kspace"] = np.zeros((S, 1, H, W), np.complex64)
    records = [{"primary_path": str(path), "file_id": path.stem}]
    with pytest.raises(ValueError, match="serves 1 coil"):
        ds = plane_universal.UniversalMRIDataset(
            records,
            coil_map_source=CoilMapSource.declared(root, "raise"),
            load_sensitivity=False,
            coil_processing_mode="none",
        )
        ds[0]
