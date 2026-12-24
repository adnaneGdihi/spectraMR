"""The slice-addressable HDF5 layout for k-space that training reads one slice at a time."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spectramr.data.h5_kspace_layout import FILTERS, rechunk_file, slice_chunked_kwargs
from spectramr.data.kspace_copy import write_kspace_copy
from tests.utils.h5py_oracle import h5py

SHAPE = (6, 4, 16, 16)


def _kspace(shape=SHAPE, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex64)


def _write_m4raw_like(path: Path, data: np.ndarray, *, chunks, compression="gzip") -> None:
    """The released M4Raw layout: one chunk is a single k-space column across all slices."""
    with h5py.File(path, "w") as f:
        ds = f.create_dataset(
            "kspace",
            data=data,
            chunks=chunks,
            compression=compression,
            compression_opts=4 if compression else None,
        )
        ds.attrs["kspace_note"] = "dataset attribute"
        f.create_dataset("ismrmrd_header", data=np.bytes_("<header/>"))
        f.create_dataset("reconstruction_rss", data=np.ones((6, 16, 16), np.float32))
        f.attrs["acquisition"] = "T101"


def test_one_chunk_is_one_slice() -> None:
    kwargs = slice_chunked_kwargs(SHAPE)
    assert kwargs["chunks"] == (1, 4, 16, 16)
    assert kwargs["compression"] == "gzip" and kwargs["compression_opts"] == 1
    assert kwargs["shuffle"] is True


def test_real_valued_storage_with_a_trailing_pair_is_chunked_per_slice() -> None:
    assert slice_chunked_kwargs((6, 4, 16, 16, 2))["chunks"] == (1, 4, 16, 16, 2)


def test_a_shape_without_a_slice_axis_raises() -> None:
    with pytest.raises(ValueError, match="slice axis"):
        slice_chunked_kwargs((16, 16))


@pytest.mark.differential
def test_rechunk_is_lossless_and_keeps_every_other_dataset_and_attribute(tmp_path: Path) -> None:
    data = _kspace()
    src, dst = tmp_path / "src.h5", tmp_path / "dst.h5"
    _write_m4raw_like(src, data, chunks=(6, 4, 16, 1))
    rechunk_file(src, dst)
    with h5py.File(dst, "r") as f:
        assert f["kspace"].chunks == (1, 4, 16, 16)
        np.testing.assert_array_equal(f["kspace"][()], data)
        assert f["kspace"].attrs["kspace_note"] == "dataset attribute"
        assert bytes(f["ismrmrd_header"][()]) == b"<header/>"
        assert f["reconstruction_rss"].shape == (6, 16, 16), "originals keep their images"
        assert f.attrs["acquisition"] == "T101"


@pytest.mark.differential
def test_rechunk_reads_a_slice_without_touching_the_others(tmp_path: Path) -> None:
    src, dst = tmp_path / "src.h5", tmp_path / "dst.h5"
    _write_m4raw_like(src, _kspace(), chunks=(6, 4, 16, 1))
    rechunk_file(src, dst)
    with h5py.File(dst, "r") as f:
        ds = f["kspace"]
        # One chunk per slice: the dataset's storage is exactly n_slices chunks.
        assert ds.id.get_num_chunks() == SHAPE[0]
        assert ds[3].shape == SHAPE[1:]


@pytest.mark.differential
def test_rechunk_handles_uncompressed_contiguous_sources(tmp_path: Path) -> None:
    data = _kspace()
    src, dst = tmp_path / "src.h5", tmp_path / "dst.h5"
    with h5py.File(src, "w") as f:
        f.create_dataset("kspace", data=data)
    rechunk_file(src, dst)
    with h5py.File(dst, "r") as f:
        assert f["kspace"].chunks == (1, 4, 16, 16)
        np.testing.assert_array_equal(f["kspace"][()], data)


@pytest.mark.differential
def test_rechunk_refuses_a_file_without_kspace(tmp_path: Path) -> None:
    src = tmp_path / "src.h5"
    with h5py.File(src, "w") as f:
        f.create_dataset("other", data=np.zeros(3))
    with pytest.raises(KeyError, match="kspace"):
        rechunk_file(src, tmp_path / "dst.h5")


@pytest.mark.differential
def test_derived_trees_are_written_slice_chunked(tmp_path: Path) -> None:
    """NEX averages and registered copies come out in the layout training reads."""
    data = _kspace()
    src, dst = tmp_path / "src.h5", tmp_path / "dst.h5"
    _write_m4raw_like(src, data, chunks=(6, 4, 16, 1))
    write_kspace_copy(src, dst, torch.from_numpy(data), {"nex_average_count": 2})
    with h5py.File(dst, "r") as f:
        assert f["kspace"].chunks == (1, 4, 16, 16)
        assert "reconstruction_rss" not in f, "derived images are still dropped"
        np.testing.assert_array_equal(f["kspace"][()], data)


@pytest.mark.differential
def test_rechunk_split_mirrors_a_directory_and_links_what_it_does_not_convert(
    tmp_path: Path,
) -> None:
    from spectramr.data.h5_kspace_layout import rechunk_split

    src, dst = tmp_path / "split", tmp_path / "out" / "split"
    src.mkdir()
    for name in ("s1_T101.h5", "s1_T102.h5"):
        _write_m4raw_like(src / name, _kspace(seed=len(name)), chunks=(6, 4, 16, 1))
    (src / "notes.txt").write_text("keep me")
    records = rechunk_split(src, dst)
    assert [r["status"] for r in records] == ["rechunked", "rechunked"]
    assert (dst / "notes.txt").is_symlink() and (dst / "notes.txt").read_text() == "keep me"
    with h5py.File(dst / "s1_T101.h5", "r") as f:
        assert f["kspace"].chunks == (1, 4, 16, 16)


@pytest.mark.differential
def test_rechunk_split_flags_a_file_whose_content_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A planted corruption must turn the verification red, not pass as a conversion."""
    from spectramr.data import h5_kspace_layout as layout

    src, dst = tmp_path / "split", tmp_path / "out"
    src.mkdir()
    _write_m4raw_like(src / "s1_T101.h5", _kspace(), chunks=(6, 4, 16, 1))
    real = layout.rechunk_file

    def corrupting(source: Path, dest: Path, filters: str) -> None:
        real(source, dest, filters)
        with h5py.File(dest, "r+") as f:
            f["kspace"][0, 0, 0, 0] = 99 + 0j

    monkeypatch.setattr(layout, "rechunk_file", corrupting)
    records = layout.rechunk_split(src, dst)
    assert records[0]["status"].startswith("mismatch: kspace")


@pytest.mark.differential
def test_rechunk_split_flags_a_dropped_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from spectramr.data import h5_kspace_layout as layout

    src, dst = tmp_path / "split", tmp_path / "out"
    src.mkdir()
    _write_m4raw_like(src / "s1_T101.h5", _kspace(), chunks=(6, 4, 16, 1))
    real = layout.rechunk_file

    def dropping(source: Path, dest: Path, filters: str) -> None:
        real(source, dest, filters)
        with h5py.File(dest, "r+") as f:
            del f["reconstruction_rss"]

    monkeypatch.setattr(layout, "rechunk_file", dropping)
    assert "reconstruction_rss" in layout.rechunk_split(src, dst)[0]["status"]


@pytest.mark.differential
@pytest.mark.parametrize(
    ("plant", "want"),
    [
        (lambda f: f["kspace"].attrs.modify("kspace_note", "other"), "kspace attribute kspace_note"),
        (lambda f: f.attrs.modify("acquisition", "T102"), "file attribute acquisition"),
        (lambda f: _retype(f, "reconstruction_rss", np.float64), "reconstruction_rss dtype"),
    ],
)
def test_rechunk_split_flags_a_changed_attribute_or_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, plant, want: str
) -> None:
    """Values equal as numbers are not enough: dtypes and attribute values must survive too."""
    from spectramr.data import h5_kspace_layout as layout

    src, dst = tmp_path / "split", tmp_path / "out"
    src.mkdir()
    _write_m4raw_like(src / "s1_T101.h5", _kspace(), chunks=(6, 4, 16, 1))
    real = layout.rechunk_file

    def planting(source: Path, dest: Path, filters: str) -> None:
        real(source, dest, filters)
        with h5py.File(dest, "r+") as f:
            plant(f)

    monkeypatch.setattr(layout, "rechunk_file", planting)
    status = layout.rechunk_split(src, dst)[0]["status"]
    assert status.startswith("mismatch:") and want in status, status


def _retype(f: h5py.File, name: str, dtype) -> None:
    data = f[name][()].astype(dtype)
    del f[name]
    f[name] = data


@pytest.mark.differential
def test_source_filters_keep_the_released_compression_one_chunk_per_slice(tmp_path: Path) -> None:
    src, dst = tmp_path / "split", tmp_path / "out"
    src.mkdir()
    _write_m4raw_like(src / "s1_T101.h5", _kspace(), chunks=(6, 4, 16, 1))
    assert [r["status"] for r in rechunk_split_source(src, dst)] == ["rechunked"]
    with h5py.File(src / "s1_T101.h5", "r") as a, h5py.File(dst / "s1_T101.h5", "r") as b:
        assert b["kspace"].chunks == (1, 4, 16, 16)
        got = (b["kspace"].compression, b["kspace"].compression_opts, b["kspace"].shuffle)
        assert got == ("gzip", 4, False)
        assert b["kspace"].dtype == a["kspace"].dtype
        assert b["reconstruction_rss"].chunks == a["reconstruction_rss"].chunks


def rechunk_split_source(src: Path, dst: Path) -> list[dict]:
    from spectramr.data.h5_kspace_layout import rechunk_split

    return rechunk_split(src, dst, filters="source")


@pytest.mark.differential
def test_an_unknown_filter_choice_raises(tmp_path: Path) -> None:
    src = tmp_path / "src.h5"
    _write_m4raw_like(src, _kspace(), chunks=(6, 4, 16, 1))
    with pytest.raises(ValueError, match="filters"):
        rechunk_file(src, tmp_path / "dst.h5", filters="lz4")


@pytest.mark.differential
def test_items_read_from_the_rechunked_files_are_bitwise_equal_for_every_slice(
    tmp_path: Path,
) -> None:
    """The VERIFY step through the plane: every slice item of a repetition group, read from the
    rechunked copy, has the bits of the item read from the released layout."""
    plane = pytest.importorskip("spectramr.data.plane.datasets.m4raw", exc_type=ImportError)
    from tests.unit.data.plane.collation._same import bits

    src, dst = tmp_path / "split", tmp_path / "out"
    src.mkdir()
    for r in (1, 2, 3):
        _write_m4raw_like(src / f"1001_T1{r:02d}.h5", _kspace(seed=r), chunks=(6, 4, 16, 1))
    assert {r["status"] for r in rechunk_split_source(src, dst)} == {"rechunked"}

    def items(root: Path):
        files = sorted(root.glob("*.h5"))
        return plane.M4RawRepetitionDataset(files, single_contrast=True, slice_level_records=True)

    a, b = items(src), items(dst)
    assert len(a) == len(b) == SHAPE[0]
    for i in range(len(a)):
        x, y = a[i], b[i]
        assert list(x.keys()) == list(y.keys())
        for k, v in x.items():
            t, u = getattr(v, "data", v), getattr(y[k], "data", y[k])
            if isinstance(t, torch.Tensor):
                assert t.dtype == u.dtype and torch.equal(bits(t), bits(u)), (i, k)


def _spy_on(monkeypatch: pytest.MonkeyPatch, module: str, calls: list[Path]) -> None:
    import importlib

    native = importlib.import_module(module).native
    real = native.rewrite_h5

    def spy(src, dst, **kw):
        calls.append(Path(dst))
        return real(src, dst, **kw)

    monkeypatch.setattr(native, "rewrite_h5", spy)


@pytest.mark.differential
def test_rechunk_publishes_through_the_native_rewrite(tmp_path: Path, monkeypatch) -> None:
    data = _kspace()
    src, dst = tmp_path / "src.h5", tmp_path / "dst.h5"
    _write_m4raw_like(src, data, chunks=(6, 4, 16, 1))
    calls: list[Path] = []
    _spy_on(monkeypatch, "spectramr.data.h5_kspace_layout", calls)
    rechunk_file(src, dst)
    assert calls == [dst]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dst.h5", "src.h5"]


@pytest.mark.differential
def test_derived_copy_publishes_through_the_native_rewrite(tmp_path: Path, monkeypatch) -> None:
    data = _kspace()
    src, dst = tmp_path / "src.h5", tmp_path / "dst.h5"
    _write_m4raw_like(src, data, chunks=(6, 4, 16, 1))
    calls: list[Path] = []
    _spy_on(monkeypatch, "spectramr.data.kspace_copy", calls)
    write_kspace_copy(src, dst, torch.from_numpy(data), {"nex_average_count": 2})
    assert calls == [dst]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dst.h5", "src.h5"]


def _h5py_rechunk(source: Path, dest: Path, filters: str) -> None:
    """The retired h5py writer of ``rechunk_file``, kept as the oracle the native copy must equal."""
    from spectramr.data.h5_kspace_layout import _storage

    with h5py.File(source, "r") as src, h5py.File(dest, "w") as dst:
        original = src["kspace"]
        for key in src:
            if key != "kspace":
                src.copy(key, dst)
        info = {"shape": original.shape, "compression": original.compression,
                "compression_opts": original.compression_opts, "shuffle": original.shuffle,
                "fletcher32": original.fletcher32}  # fmt: skip
        out = dst.create_dataset("kspace", data=original[()], **_storage(info, filters))
        out.attrs.update(original.attrs)
        dst.attrs.update(src.attrs)


def _h5py_kspace_copy(source: Path, dest: Path, kspace, attrs) -> None:
    """The retired h5py writer of ``write_kspace_copy``."""
    with h5py.File(source, "r") as src, h5py.File(dest, "w") as dst:
        dropped = [key for key in src if key.startswith("reconstruction_")]
        for key in src:
            if key != "kspace" and key not in dropped:
                src.copy(key, dst)
        original = src["kspace"]
        data = kspace.numpy()
        if not np.issubdtype(original.dtype, np.complexfloating):
            data = np.stack([data.real, data.imag], axis=-1)
        out = dst.create_dataset(
            "kspace", data=data.astype(original.dtype), **slice_chunked_kwargs(data.shape)
        )
        out.attrs.update(original.attrs)
        dst.attrs.update(src.attrs)
        dst.attrs.update(attrs)
        dst.attrs["dropped_kspace_derived_datasets"] = dropped


def _content(path: Path) -> dict:
    out: dict = {}
    with h5py.File(path, "r") as f:

        def visit(name, obj):
            attrs = {k: (np.asarray(v).dtype.str, np.asarray(v).tolist()) for k, v in obj.attrs.items()}
            if isinstance(obj, h5py.Dataset):
                v = obj[()]
                value = v.tolist() if obj.dtype.kind == "O" else (obj.dtype.str, v.tobytes())
                out[name] = (value, obj.shape, obj.chunks, obj.compression,
                             obj.compression_opts, obj.shuffle, attrs)  # fmt: skip
            else:
                out[name] = attrs

        f.visititems(visit)
        out["/"] = {k: (np.asarray(v).dtype.str, np.asarray(v).tolist()) for k, v in f.attrs.items()}
    return out


@pytest.mark.differential
@pytest.mark.parametrize("filters", FILTERS)
def test_rechunk_equals_the_retired_h5py_writer(tmp_path: Path, filters: str) -> None:
    src = tmp_path / "src.h5"
    _write_m4raw_like(src, _kspace(), chunks=(6, 4, 16, 1))
    rechunk_file(src, tmp_path / "new.h5", filters)
    _h5py_rechunk(src, tmp_path / "old.h5", filters)
    assert _content(tmp_path / "new.h5") == _content(tmp_path / "old.h5")


@pytest.mark.differential
@pytest.mark.parametrize("real_storage", [False, True])
def test_derived_copy_equals_the_retired_h5py_writer(tmp_path: Path, real_storage: bool) -> None:
    data = _kspace()
    stored = np.stack([data.real, data.imag], -1).astype(np.float32) if real_storage else data
    src = tmp_path / "src.h5"
    _write_m4raw_like(src, stored, chunks=(6, 4, 16, 1, 2) if real_storage else (6, 4, 16, 1))
    new = torch.from_numpy(_kspace(seed=1))
    attrs = {"nex_average_count": 2, "registration_shift": np.array([0.5, -1.0]), "ref": "T1"}
    write_kspace_copy(src, tmp_path / "new.h5", new, attrs)
    _h5py_kspace_copy(src, tmp_path / "old.h5", new, attrs)
    assert _content(tmp_path / "new.h5") == _content(tmp_path / "old.h5")


def test_a_fletcher32_source_is_refused_under_source_filters(tmp_path: Path) -> None:
    src = tmp_path / "src.h5"
    with h5py.File(src, "w") as f:
        f.create_dataset("kspace", data=_kspace(), chunks=(6, 4, 16, 1), fletcher32=True)
    with pytest.raises(NotImplementedError, match="fletcher32"):
        rechunk_file(src, tmp_path / "dst.h5", filters="source")
    assert not (tmp_path / "dst.h5").exists()


def test_rechunk_split_drops_cached_handles_and_probes_natively(tmp_path: Path, monkeypatch) -> None:
    from spectramr.core import native_extension
    from spectramr.data import h5_kspace_layout as layout
    from tests.unit.data.readers._native_fixtures import CountingExtension

    (tmp_path / "in").mkdir()
    _write_m4raw_like(tmp_path / "in" / "a.h5", _kspace(), chunks=(6, 4, 16, 1))
    spy = CountingExtension(native_extension.spectramr_io)
    monkeypatch.setattr(native_extension, "spectramr_io", spy)
    [record] = layout.rechunk_split(tmp_path / "in", tmp_path / "out")
    assert record["status"] == "rechunked"
    assert spy.calls["hdf5_close_all"] == 1 and spy.calls["hdf5_info"] >= 3


@pytest.mark.differential
@pytest.mark.parametrize("corrupt", [False, True], ids=["copied", "changed"])
def test_rechunk_split_verifies_record_datasets_and_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corrupt: bool
) -> None:
    from spectramr.data import h5_kspace_layout as layout

    src, dst = tmp_path / "split", tmp_path / "out"
    src.mkdir()
    _write_m4raw_like(src / "a.h5", _kspace(), chunks=(6, 4, 16, 1))
    with h5py.File(src / "a.h5", "r+") as f:
        f["cmp"] = np.array([(1, 2.0), (3, 4.0)], dtype=[("a", "i4"), ("b", "f8")])
        f.create_dataset("vec", (2,), dtype=np.dtype((np.float32, 3)))
    real = layout.rechunk_file

    def corrupting(source: Path, dest: Path, filters: str) -> None:
        real(source, dest, filters)
        with h5py.File(dest, "r+") as f:
            f["cmp"][1] = (3, 5.0)

    if corrupt:
        monkeypatch.setattr(layout, "rechunk_file", corrupting)
    status = layout.rechunk_split(src, dst)[0]["status"]
    assert status == ("mismatch: cmp values differ" if corrupt else "rechunked")
