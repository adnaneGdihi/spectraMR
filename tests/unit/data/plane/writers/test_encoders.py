"""The native encoders behind the plane ``WriterService``: NIfTI against nibabel's stream, PNG
grids against torchvision's pixels, and the snapshot writer's PNGs against a re-encode."""

from __future__ import annotations

import gzip
import io

import numpy as np
import pytest
import torch

from spectramr.data.plane._native import native
from spectramr.data.plane.writers import WriterService, encoders
from tests.utils.nibabel_oracle import nib
from tests.utils.pil_oracle import Image

pytestmark = pytest.mark.unit
PLANE = WriterService()
QUATERNION = slice(256, 268)  # the header's f32 quaternion; the writer computes it in f64


def _volume(shape=(12, 10, 6), seed=0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(shape).astype(np.float32)


def _affine() -> np.ndarray:
    a = np.diag([0.8, 0.9, 2.5, 1.0])
    a[:3, 3] = [-10.0, 4.0, 7.5]
    return a


def _inflated(path) -> bytes:
    return gzip.decompress(path.read_bytes())


def assert_same_nifti(path_a, path_b) -> None:
    """Oracle: the inflated NIfTI streams are byte-identical bar the quaternion."""
    a, b = bytearray(_inflated(path_a)), bytearray(_inflated(path_b))
    a[QUATERNION] = b[QUATERNION] = bytes(12)
    assert a == b


def assert_same_pixels(png_a, png_b) -> None:
    a, b = Image.open(png_a), Image.open(png_b)
    assert a.mode == b.mode and a.size == b.size
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


@pytest.mark.differential
def test_nifti_inflates_to_what_nib_save_writes(tmp_path):
    vol = _volume()
    nib.save(nib.Nifti1Image(vol, _affine()), tmp_path / "ref.nii.gz")
    PLANE.write_volume(tmp_path / "nat.nii.gz", vol, _affine())
    assert_same_nifti(tmp_path / "ref.nii.gz", tmp_path / "nat.nii.gz")
    ref, got = nib.load(tmp_path / "ref.nii.gz"), nib.load(tmp_path / "nat.nii.gz")
    np.testing.assert_array_equal(np.asarray(got.dataobj), vol)
    np.testing.assert_array_equal(got.affine, ref.affine)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["nat.nii.gz", "ref.nii.gz"]


def test_nifti_is_one_deterministic_member_at_the_declared_level(tmp_path):
    PLANE.write_volume(tmp_path / "a.nii.gz", _volume())
    raw = _inflated(tmp_path / "a.nii.gz")
    assert (tmp_path / "a.nii.gz").read_bytes() == native.gzip_compress(
        raw, encoders.NIFTI_GZIP_LEVEL
    )


@pytest.mark.differential
def test_a_multi_member_nifti_loads_in_nibabel(tmp_path):
    vol = _volume((128, 128, 64), seed=2)  # 4 MiB: four members of 1 MiB at 4 threads
    raw = nib.Nifti1Image(vol, _affine()).to_bytes()
    native.write_gzip(tmp_path / "m.nii.gz", raw, 6, 4)
    assert (tmp_path / "m.nii.gz").read_bytes() != native.gzip_compress(raw, 6, 1)
    np.testing.assert_array_equal(np.asarray(nib.load(tmp_path / "m.nii.gz").dataobj), vol)


@pytest.mark.differential
@pytest.mark.parametrize(
    ("tensor", "kwargs"),
    [
        (torch.rand(1, 1, 33, 20), {}),
        (torch.rand(3, 40, 24), {}),
        (torch.rand(5, 1, 16, 16) * 1.4 - 0.2, {"nrow": 2}),
        (torch.rand(4, 3, 8, 12), {"nrow": 3, "padding": 1, "normalize": True}),
    ],
)
def test_save_image_matches_torchvision_pixel_for_pixel(tmp_path, tensor, kwargs):
    from torchvision.utils import save_image as torchvision_save_image

    torchvision_save_image(tensor, tmp_path / "tv.png", **kwargs)
    PLANE.write_image_grid(tmp_path / "nat.png", tensor, **kwargs)
    assert_same_pixels(tmp_path / "tv.png", tmp_path / "nat.png")


@pytest.mark.differential
def test_write_png_decodes_to_the_input(tmp_path):
    img = np.random.default_rng(5).integers(0, 65536, (9, 7), dtype=np.uint16)
    PLANE.write_image(tmp_path / "a.png", img.T)  # a transposed view is made contiguous first
    np.testing.assert_array_equal(
        np.asarray(Image.open(tmp_path / "a.png")).astype(np.uint16), img.T
    )


def _snapshot_pngs(root) -> list:
    from spectramr.core import snapshot_trace as st
    from spectramr.infrastructure.training.snapshot.writer import TraceWriter

    g = torch.Generator().manual_seed(0)
    trace = st.SnapshotTrace(phase="train", step=1)
    with st.active(trace):
        st.record("model", "output[generator]", {"out": torch.rand(1, 1, 24, 20, generator=g)})
        st.record("batch", "maps", {"coil_maps": torch.rand(1, 4, 24, 20, generator=g)})
    TraceWriter(root).write(trace, {"strategy": "X"})
    return sorted(root.rglob("*.png"))


def _is_native_png(path) -> bool:
    """The native encoder is deterministic, so re-encoding the decoded pixels reproduces it."""
    pixels = np.ascontiguousarray(np.asarray(Image.open(path)))
    return path.read_bytes() == native.png_encode(
        pixels, encoders.PNG_COMPRESSION, encoders.PNG_FILTER
    )


@pytest.mark.differential
def test_the_snapshot_writer_writes_native_pngs(tmp_path):
    pngs = [p for p in _snapshot_pngs(tmp_path) if p.name != "overview.png"]  # matplotlib's
    assert len(pngs) >= 2 and all(_is_native_png(p) for p in pngs)


# Planted violations: the equality helpers must fail on a one-byte or one-pixel defect.
@pytest.mark.differential
def test_a_one_byte_change_in_the_nifti_stream_fails_the_oracle(tmp_path):
    vol = _volume()
    PLANE.write_volume(tmp_path / "a.nii.gz", vol, _affine())
    raw = bytearray(nib.Nifti1Image(vol, _affine()).to_bytes())
    raw[-3] ^= 0x01
    (tmp_path / "b.nii.gz").write_bytes(native.gzip_compress(bytes(raw)))
    with pytest.raises(AssertionError):
        assert_same_nifti(tmp_path / "a.nii.gz", tmp_path / "b.nii.gz")


@pytest.mark.differential
def test_a_one_pixel_change_fails_the_png_oracle(tmp_path):
    img = np.zeros((6, 6, 3), np.uint8)
    PLANE.write_image(tmp_path / "a.png", img)
    img[2, 3, 1] = 1
    Image.fromarray(img).save(tmp_path / "b.png")
    with pytest.raises(AssertionError):
        assert_same_pixels(io.BytesIO((tmp_path / "a.png").read_bytes()), tmp_path / "b.png")


@pytest.mark.differential
def test_a_png_the_native_encoder_did_not_write_is_not_taken_for_one(tmp_path):
    Image.fromarray(np.zeros((6, 6, 3), np.uint8)).save(tmp_path / "pil.png")
    assert not _is_native_png(tmp_path / "pil.png")


@pytest.mark.parametrize(("compressed", "oracle"), [(True, np.savez_compressed), (False, np.savez)])
def test_npz_reads_back_as_numpy_wrote_it(tmp_path, compressed, oracle):
    arrays = {"a": _volume(), "b": np.arange(4, dtype=np.int32)}
    encoders.native_npz(str(tmp_path / "n.npz"), arrays, compressed=compressed)
    oracle(tmp_path / "o.npz", **arrays)
    got, want = np.load(tmp_path / "n.npz"), np.load(tmp_path / "o.npz")
    assert list(got) == list(want)
    assert all(got[k].dtype == want[k].dtype and np.array_equal(got[k], want[k]) for k in want)
    if not compressed:
        assert (tmp_path / "n.npz").read_bytes() == (tmp_path / "o.npz").read_bytes()


def test_the_nifti_header_options_reach_the_native_writer(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(native, "write_nifti", lambda path, a, aff, **kw: seen.update(kw))
    payload = {"array": _volume(), "affine": _affine(), "zooms": None, "units": None,
               "header": {"recipe": "scanner", "vector": False, "pair": True}}  # fmt: skip
    encoders.native_nifti(str(tmp_path / "v.hdr"), payload)
    assert seen["recipe"] == "scanner" and seen["pair"] is True and "gzip_level" not in seen
