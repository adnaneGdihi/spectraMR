import gzip
import struct

import numpy as np
import pytest
import torch

from spectramr.data import encodings as enc
from tests.utils.nibabel_oracle import nib

AFFINE = np.diag([2.0, 3.0, 4.0, 1.0])


def _save(tmp_path, array, dtype=None, slope_inter=None, name="v.nii.gz"):
    img = nib.Nifti1Image(array, AFFINE)
    if dtype is not None:
        img.header.set_data_dtype(dtype)
    if slope_inter is not None:
        img.header.set_slope_inter(*slope_inter)
    nib.save(img, tmp_path / name)
    return tmp_path / name


@pytest.mark.parametrize("dtype", ["int16", "uint16"])
def test_integer_encoding_round_trips_within_one_step(dtype):
    a = np.linspace(-3.0, 9.0, 120).reshape(4, 5, 6)
    stored, slope, inter = enc.encode(a, dtype)
    assert stored.dtype == np.dtype(dtype)
    assert np.abs(enc.decode(stored, slope, inter) - a).max() <= slope


@pytest.mark.parametrize("dtype", ["float16", "float32", "float64"])
def test_float_encoding_is_unscaled(dtype):
    stored, slope, inter = enc.encode(np.ones((2, 2, 2)), dtype)
    assert stored.dtype == np.dtype(dtype) and (slope, inter) == (1.0, 0.0)


def test_constant_volume_encodes_to_the_intercept():
    stored, slope, inter = enc.encode(np.full((2, 2, 2), 7.0), "int16")
    assert not stored.any() and enc.decode(stored, slope, inter).max() == 7.0


@pytest.mark.parametrize(
    "bad, dtype",
    [(np.ones(2), "int8"), (np.array([np.nan]), "int16"), (np.array([1e6]), "float16")],
)
def test_unsupported_or_unrepresentable_input_raises(bad, dtype):
    with pytest.raises(ValueError):
        enc.encode(bad, dtype)


def test_complex_has_no_scalar_encoding():
    with pytest.raises(ValueError):
        enc.encode(np.ones(2, np.complex64), "float32")


def test_zero_or_nan_slope_means_unscaled():
    a = np.arange(4, dtype=np.int16)
    assert enc.decode(a, 0.0, 0.0) is a and enc.decode(a, float("nan"), float("nan")) is a


@pytest.mark.differential
def test_reads_native_dtype_affine_and_channels_first(tmp_path):
    arr = np.arange(210, dtype=np.int16).reshape(5, 6, 7)
    tensor, affine = enc.read_nifti(_save(tmp_path, arr))
    assert tensor.dtype == torch.int16 and tuple(tensor.shape) == (1, 5, 6, 7)
    assert torch.equal(tensor[0], torch.from_numpy(arr)) and affine.dtype == np.float64
    assert np.array_equal(affine, AFFINE)
    assert enc.read_nifti_geometry(tmp_path / "v.nii.gz")[0] == (1, 5, 6, 7)


@pytest.mark.differential
def test_uint16_widens_to_int32_and_4d_puts_channels_first(tmp_path):
    arr = np.arange(120, dtype=np.uint16).reshape(2, 3, 4, 5)
    tensor, _ = enc.read_nifti(_save(tmp_path, arr))
    assert tensor.dtype == torch.int32 and tuple(tensor.shape) == (5, 2, 3, 4)
    assert enc.read_nifti_geometry(tmp_path / "v.nii.gz")[0] == (5, 2, 3, 4)


@pytest.mark.differential
def test_scaled_file_is_decoded_to_float32(tmp_path):
    arr = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    p = _save(tmp_path, arr, np.int16, (0.5, 10.0))
    tensor, _ = enc.read_nifti(p)
    assert tensor.dtype == torch.float32 and tensor[0, 0, 0, 1].item() == 10.5


def test_five_dimensional_with_non_singleton_axis_raises():
    with pytest.raises(ValueError):
        enc._to_channels_first(np.zeros((2, 2, 2, 2, 2)))


def _header_scaled(tmp_path, name, array, slope, inter):
    # nibabel rewrites scl_* on save, so the scaling is patched into the written header bytes.
    path = tmp_path / f"{name}.nii"
    nib.Nifti1Image(array, AFFINE).to_filename(str(path))
    raw = bytearray(path.read_bytes())
    raw[112:120] = struct.pack("<ff", slope, inter)
    path.write_bytes(bytes(raw))
    gz = tmp_path / f"{name}.nii.gz"
    gz.write_bytes(gzip.compress(bytes(raw)))
    return path, gz


_RNG = np.random.default_rng(0)
_SCALED_CASES = [
    ("int16", (_RNG.standard_normal((7, 5, 4)) * 1000).astype(np.int16), 0.0137, -3.25),
    ("float32", (_RNG.standard_normal((7, 5, 4)) * 1000).astype(np.float32), 1.7, 0.3),
    ("int32", (_RNG.standard_normal((7, 5, 4)) * 3e7).astype(np.int32), 1.000001, 0.5),
    ("slope0", _RNG.integers(-500, 500, (7, 5, 4)).astype(np.int16), 0.0, 7.0),
    ("nan", _RNG.integers(-500, 500, (7, 5, 4)).astype(np.int16), float("nan"), float("nan")),
    ("uint16", _RNG.integers(0, 60000, (7, 5, 4)).astype(np.uint16), float("nan"), float("nan")),
]


@pytest.mark.differential
@pytest.mark.parametrize(("name", "array", "slope", "inter"), _SCALED_CASES)
def test_volumes_and_the_reader_facade_decode_nifti_bit_for_bit(
    tmp_path, name, array, slope, inter
):
    from spectramr.data.readers.native import read_nifti as facade_read_nifti
    from spectramr.data.readers.registry import Selector

    for path in _header_scaled(tmp_path, name, array, slope, inter):
        mine = enc.read_nifti(path)[0][0].numpy()
        theirs = facade_read_nifti(path, Selector(), None).array.numpy()
        if name == "uint16":
            # The one difference: volumes widens unscaled uint16 to int32, the facade does not.
            assert (mine.dtype, theirs.dtype) == (np.int32, np.uint16)
            theirs = theirs.astype(np.int32)
        assert mine.dtype == theirs.dtype
        assert np.ascontiguousarray(mine).tobytes() == np.ascontiguousarray(theirs).tobytes()
        scaled = not (np.isnan(slope) or slope == 0.0)
        assert mine.dtype == (np.float32 if scaled else theirs.dtype)


@pytest.mark.differential
def test_big_endian_nifti_is_read_by_volumes(tmp_path):
    header = nib.Nifti1Header(endianness=">")
    header.set_data_dtype(">i2")
    path = tmp_path / "be.nii"
    nib.Nifti1Image(np.arange(140, dtype=">i2").reshape(7, 5, 4), AFFINE, header).to_filename(
        str(path)
    )
    tensor, _ = enc.read_nifti(path)
    assert tensor.dtype == torch.int16 and tensor.flatten()[:3].tolist() == [0, 1, 2]


@pytest.mark.differential
def test_a_nifti_pair_is_read_and_an_analyze_pair_is_refused(tmp_path):
    stored = np.arange(60, dtype=np.int16).reshape(3, 4, 5)
    path = tmp_path / "pair.hdr"
    nib.Nifti1Pair(stored, AFFINE).to_filename(str(path))
    tensor, affine = enc.read_nifti(path)
    assert np.array_equal(tensor[0].numpy(), stored) and np.allclose(affine, AFFINE)
    path = tmp_path / "analyze.hdr"
    nib.Spm2AnalyzeImage(stored, AFFINE).to_filename(str(path))
    with pytest.raises(ValueError, match="not a NIfTI-1 pair header"):
        enc.read_nifti(path)


def _nibabel_write_nifti(tensor, affine, path):
    """The retired nibabel recipe of ``write_nifti``, kept as the oracle its bytes must equal."""
    data = tensor[0] if tensor.shape[0] == 1 else tensor[np.newaxis].permute(2, 3, 4, 0, 1)
    pair = str(path).endswith(".hdr")
    img = (nib.Nifti1Pair if pair else nib.Nifti1Image)(np.asarray(data), affine)
    if tensor.shape[0] > 1:
        img.header.set_intent("vector")
    img.header["qform_code"] = 1
    img.header["sform_code"] = 0
    nib.save(img, str(path))


def _bytes(path):
    raw = path.read_bytes()
    if path.suffix == ".gz":
        return gzip.decompress(raw)
    if path.suffix == ".hdr":
        return raw + path.with_suffix(".img").read_bytes()
    return raw


@pytest.mark.differential
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int16, torch.uint8, torch.float64])
@pytest.mark.parametrize("suffix", [".nii", ".nii.gz", ".hdr"])
def test_write_nifti_bytes_equal_the_retired_nibabel_writer(tmp_path, channels, dtype, suffix):
    tensor = (torch.rand(channels, 5, 6, 4) * 100).to(dtype)
    affine = np.diag([1.5, 2.0, 3.0, 1.0])
    affine[:3, 3] = [1.0, 2.0, 3.0]
    (tmp_path / "old").mkdir()
    (tmp_path / "new").mkdir()
    _nibabel_write_nifti(tensor, affine, tmp_path / "old" / f"v{suffix}")
    enc.write_nifti(tensor, affine, tmp_path / "new" / f"v{suffix}")
    assert _bytes(tmp_path / "new" / f"v{suffix}") == _bytes(tmp_path / "old" / f"v{suffix}")


def test_write_nifti_goes_through_the_writer_service(tmp_path, monkeypatch):
    from spectramr.data.plane.writers import service

    seen = []
    monkeypatch.setattr(service.WRITER, "_publish", lambda path, fmt, payload: seen.append(fmt))
    enc.write_nifti(torch.zeros(1, 2, 2, 2), np.eye(4), tmp_path / "v.nii.gz")
    assert seen == ["nifti_gz"]


@pytest.mark.parametrize("name", ["v.png", "v.hdr.gz"])
def test_write_nifti_refuses_a_suffix_it_does_not_write(tmp_path, name):
    with pytest.raises(ValueError, match=r"no writer for this suffix|write_channel_volume writes"):
        enc.write_nifti(torch.zeros(1, 2, 2, 2), np.eye(4), tmp_path / name)
