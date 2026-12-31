"""The vendor raw and image readers behind ``read()``, on files the library's testing writers make.

No scanner's own file is available: the known answer is the array each test writes.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from spectramr_io.testing import bruker, ge, philips

from spectramr.data.readers import Selector, read


def _lines(n: int = 6, channels: int = 2, samples: int = 16) -> np.ndarray:
    v = np.random.default_rng(0).integers(-3000, 3000, (2, n, channels, samples))
    return (v[0] + 1j * v[1]).astype(np.complex64)


def _write(kind: str, root, data: np.ndarray):
    if kind == "bruker_fid":
        return bruker.write_fid(root / "5", data)
    if kind == "bruker_folder":
        return bruker.write_rawdata(root / "5", data).parent
    if kind == "philips":
        return philips.write_list_data(
            root / "raw_001",
            [philips.Vectors(v, channels=(0, 1), labels={"ky": i}) for i, v in enumerate(data)],
        )
    return ge.write_pfile(root / "P00512.7", data[None, None])


@pytest.mark.parametrize("kind", ["bruker_fid", "bruker_folder", "philips", "ge"])
def test_a_raw_file_reads_as_lines_channels_samples(tmp_path, kind):
    data = _lines()
    path = _write(kind, tmp_path, data)
    record = read(path)
    assert record.array.dtype == torch.complex64
    np.testing.assert_array_equal(record.array.numpy(), data)
    assert record.attrs["source_format"] == kind.split("_")[0]
    out = torch.empty(2, 2, 16, dtype=torch.complex64)
    read(path, slice(1, 3), out=out)  # ty: ignore[invalid-argument-type]
    np.testing.assert_array_equal(out.numpy(), data[1:3])


def test_a_2dseq_reads_in_its_units(tmp_path):
    data = np.arange(4 * 5 * 3).reshape(4, 5, 3)
    path = bruker.write_2dseq(tmp_path / "5", data, slope=0.5, offset=1.0)
    record = read(path)
    assert record.array.dtype == torch.float32
    np.testing.assert_array_equal(record.array.numpy(), data * 0.5 + 1.0)
    assert read(path, Selector(float_dtype="float64")).array.dtype == torch.float64
    with pytest.raises(ValueError, match="cannot decode into a caller buffer"):
        read(path, out=torch.empty(4, 5, 3))


def test_a_variant_the_library_does_not_read_is_refused_by_name(tmp_path):
    path = ge.write_pfile(tmp_path / "P1.7", _lines()[None, None], rev=16.0)
    with pytest.raises(NotImplementedError, match=r"revision 16\.000"):
        read(path)


def test_a_dicom_folder_of_two_volumes_is_read_by_name(tmp_path):
    from spectramr_io.testing.dicom import write_series

    from spectramr.data.readers.dicom_volumes import list_dicom_volumes

    one, two = (write_series(tmp_path / n, n=3, shape=(5, 6), seed=s) for s, n in enumerate("ab"))
    for i, f in enumerate(sorted(two.iterdir())):
        f.rename(one / f"b{i}.dcm")
    names = [v["name"] for v in list_dicom_volumes(one)]
    assert len(names) == 2
    volumes = [read(one, Selector(key=n)) for n in names]
    assert [v.attrs["volume"]["name"] for v in volumes] == names  # ty: ignore[invalid-typed-dict-key]
    assert not torch.equal(volumes[0].array, volumes[1].array)
    with pytest.raises(ValueError, match="holds 2 volumes"):
        read(one)
