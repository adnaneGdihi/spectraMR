"""The HDF5 fixture writes through spectramr_io and reads back what h5py reads; what it cannot keep raises."""

import numpy as np
import pytest

from tests.utils import h5_fixture as h5
from tests.utils.h5py_oracle import h5py

A = np.arange(24, dtype=np.float32).reshape(2, 3, 4)


@pytest.mark.differential
def test_a_written_file_reads_back_through_h5py(tmp_path):
    with h5.File(tmp_path / "a.h5", "w") as f:
        f.create_dataset("kspace", data=A.astype(np.complex64))
        f.create_group("g").create_dataset("x", data=A)
        f.attrs["acc"] = 4
        f.attrs["name"] = "m"
    with h5py.File(tmp_path / "a.h5", "r") as ref:
        np.testing.assert_array_equal(ref["kspace"][()], A.astype(np.complex64))
        np.testing.assert_array_equal(ref["g/x"][()], A)
        assert ref.attrs["acc"] == 4 and ref.attrs["name"] == "m"


@pytest.mark.differential
def test_the_read_side_agrees_with_h5py_on_a_file_h5py_wrote(tmp_path):
    with h5py.File(tmp_path / "r.h5", "w") as ref:
        ref.create_dataset("a", data=A)
        ref.create_dataset("g/b", data=A[0])
        ref.attrs["k"] = 7
    with h5.File(tmp_path / "r.h5") as f:
        assert sorted(f.keys()) == ["a", "g"] and "g/b" in f and "zz" not in f
        assert f["a"].shape == (2, 3, 4) and f["a"].dtype == np.float32
        np.testing.assert_array_equal(f["g"]["b"][()], A[0])
        np.testing.assert_array_equal(f["a"][1, :2], A[1, :2])
        assert f.attrs["k"] == 7


def test_append_keeps_what_is_there(tmp_path):
    h5.write(tmp_path / "a.h5", {"x": A})
    with h5.File(tmp_path / "a.h5", "a") as f:
        f.create_dataset("y", data=A * 2)
        f.attrs["late"] = 1
    with h5.File(tmp_path / "a.h5") as f:
        assert sorted(f.keys()) == ["x", "y"] and f.attrs["late"] == 1
        np.testing.assert_array_equal(f["y"][()], A * 2)


def test_a_dataset_attribute_and_a_compressed_dataset_round_trip(tmp_path):
    with h5.File(tmp_path / "a.h5", "w") as f:
        f.create_dataset("x", data=A, compression="gzip", chunks=(1, 3, 4)).attrs["unit"] = "au"
    with h5.File(tmp_path / "a.h5") as f:
        assert f["x"].attrs["unit"] == "au"
        np.testing.assert_array_equal(f["x"][()], A)


def test_a_write_in_a_read_file_raises(tmp_path):
    h5.write(tmp_path / "a.h5", {"x": A})
    with h5.File(tmp_path / "a.h5") as f, pytest.raises(TypeError, match="oracle"):
        f.create_dataset("y", data=A)


def test_a_missing_file_raises_on_read(tmp_path):
    with pytest.raises(FileNotFoundError):
        h5.File(tmp_path / "none.h5")


@pytest.mark.parametrize(
    "build",
    [
        lambda f: f.create_dataset("s", data=np.array(["a", "b"], dtype=object)),
        lambda f: f.create_dataset("x", data=A, maxshape=(None, 3, 4)),
        lambda f: f.create_group("empty"),
        lambda f: (f.create_group("g").attrs.update(k=1), f["g"].create_dataset("d", data=A)),
    ],
    ids=["object-dtype", "resizable", "empty-group", "group-attrs"],
)
def test_what_spectramr_io_cannot_write_raises_instead_of_being_dropped(tmp_path, build):
    with pytest.raises(TypeError, match="oracle"), h5.File(tmp_path / "a.h5", "w") as f:
        build(f)


def test_planted_a_dropped_dataset_turns_the_round_trip_red(tmp_path):
    """The comparison used above fails when a dataset is lost or changed."""
    h5.write(tmp_path / "a.h5", {"x": A})
    with h5.File(tmp_path / "a.h5") as f:
        with pytest.raises(AssertionError):
            np.testing.assert_array_equal(f["x"][()], A + 1)
        assert "y" not in f


def test_r_plus_replaces_and_deletes_a_top_level_dataset(tmp_path):
    h5.write(tmp_path / "a.h5", {"kspace": A, "other": A}, {"k": 1})
    with h5.File(tmp_path / "a.h5", "r+") as f:
        f["other"][...] = A + 1
        del f["kspace"]
        f.create_dataset("kspace", data=A * 3)
    with h5.File(tmp_path / "a.h5") as f:
        np.testing.assert_array_equal(f["other"][()], A + 1)
        np.testing.assert_array_equal(f["kspace"][()], A * 3)
        assert f.attrs["k"] == 1


def test_a_bytes_dataset_is_written_as_a_string_dataset(tmp_path):
    with h5.File(tmp_path / "a.h5", "w") as f:
        f["ismrmrd_header"] = np.bytes_(b"<xml/>")
    assert bytes(h5.File(tmp_path / "a.h5")["ismrmrd_header"][()]) == b"<xml/>"


@pytest.mark.differential
def test_the_dataset_is_a_copy_not_the_callers_array(tmp_path):
    x = A.copy()
    with h5.File(tmp_path / "a.h5", "w") as f:
        f.create_dataset("x", data=x)
        x[...] = -1
    with h5py.File(tmp_path / "a.h5") as ref:
        np.testing.assert_array_equal(ref["x"][()], A)


def test_a_delete_that_would_drop_a_sibling_raises(tmp_path):
    h5.write(tmp_path / "a.h5", {"kspace": A, "kspace_extra": A})
    with pytest.raises(TypeError, match="oracle"), h5.File(tmp_path / "a.h5", "r+") as f:
        del f["kspace"]
