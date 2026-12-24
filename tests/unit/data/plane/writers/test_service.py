"""The plane ``WriterService``: suffix to format, the dtype rule, layouts, refusals and one atomic
publish per file. Written files are held to the digests of what the retired Python writers
produced (``owner_frozen.json``): decoded content, header fields, and the bytes of ``.nii`` and
``.npy``, which nothing compresses."""

from __future__ import annotations

import gzip
import hashlib
import os
import typing

import numpy as np
import pytest
import torch

from spectramr.config.schemas.data import OutputChannelSchema
from spectramr.data.plane.writers import (
    OUTPUT_DTYPES,
    VolumeLayout,
    WriterService,
    encoder_for,
    encoders,
    format_for,
    registry,
    writer_backend_provenance,
    writer_formats,
)
from spectramr.data.plane.writers import service as service_module
from tests.unit.data.plane.writers._frozen import digest, frozen
from tests.utils import h5_fixture as h5fx
from tests.utils.nibabel_oracle import nib
from tests.utils.png_fixture import open_png

pytestmark = pytest.mark.unit
PLANE = WriterService()
AFFINE = np.array([[0.8, 0, 0, -10], [0, 0.9, 0, 4], [0, 0, 2.5, 7.5], [0, 0, 0, 1]])
VOLUME_NAMES = ["v.nii", "v.nii.gz", "v.h5", "v.npy", "V.NII"]
VOLUME_SHAPES = [(5, 6, 4), (1, 6, 4), (5, 1, 4)]
IMAGES = [
    np.arange(12, dtype=np.uint8).reshape(3, 4),
    np.full((3, 4), 513, np.uint16),
    np.zeros((3, 4, 3), np.uint8),
    np.ones((3, 4, 4), np.uint8),
]
REFUSALS = [
    lambda w: w.write_image("a.nii.gz", np.zeros((2, 2), np.uint8)),
    lambda w: w.write_arrays("a.png", {"a": np.zeros(2)}),
    lambda w: w.write_volume("a.txt", np.zeros(2)),
    lambda w: w.write_volume("a.npy", np.zeros((2, 2, 2)), zooms=(1, 1, 1)),
    lambda w: w.write_arrays("a.npy", {"a": np.zeros(2), "b": np.zeros(2)}),
    lambda w: w.write_image("a.png", np.zeros((2, 2), np.float32)),
    lambda w: w.write_image("a.png", np.zeros((2, 2), np.uint8), mode="RGB"),
    lambda w: w.write_volume("a.nii", np.zeros((2, 2, 2)), layout="sideways"),
    lambda w: w.cast(np.zeros(2), "int32"),
    lambda w: w.cast(np.zeros(2, np.complex64), "int16"),
]
CAST_INPUT = np.array([0.5, 1.5, 2.5, -7e4, 7e4, np.nan], np.float32)


def _vol(shape=(5, 6, 4), dtype=np.float32):
    return (np.random.default_rng(0).standard_normal(shape) * 100).astype(dtype)


def _read(path):
    fmt = format_for(path)
    if fmt.startswith("nifti"):
        img = nib.load(path)
        h = img.header
        return (
            np.asanyarray(img.dataobj),
            img.affine,
            h.get_zooms(),
            h.get_xyzt_units(),
            h.get_data_dtype(),
            int(h["qform_code"]),
            int(h["sform_code"]),
        )
    if fmt == "h5":
        with h5fx.File(path) as f:
            return {k: f[k][()] for k in f}
    if fmt == "png":
        im = open_png(path)
        return im.mode, np.asarray(im)
    if fmt == "npz":
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    return np.load(path)


def written_cases():
    """``(key, file name, write)`` for each file the digests record."""
    for name in VOLUME_NAMES:
        for layout in VolumeLayout:
            for shape in VOLUME_SHAPES:
                vol = _vol(shape)
                yield (
                    f"volume[{name},{layout.value},{shape}]",
                    name,
                    lambda w, p, vol=vol, layout=layout: w.write_volume(
                        p, vol, AFFINE, layout=layout
                    ),
                )
    fortran = np.asfortranarray(_vol((4, 3, 2), np.int16))
    yield (
        "volume[header_fields,fortran]",
        "v.nii",
        lambda w, p: w.write_volume(p, fortran, AFFINE, zooms=(1, 2, 3), units="mm"),
    )
    for name in ("a.h5", "a.npz", "a.npy"):
        arrays = {"x": _vol()} if name.endswith(".npy") else {"x": _vol(), "m": _vol() > 0}
        yield f"arrays[{name}]", name, lambda w, p, arrays=arrays: w.write_arrays(p, arrays)
    for i, img in enumerate(IMAGES):
        yield f"image[{i}]", "s.png", lambda w, p, img=img: w.write_image(p, img)
    grid = torch.rand(3, 1, 8, 8, generator=torch.Generator().manual_seed(0))
    yield "grid", "g.png", lambda w, p: w.write_image_grid(p, grid, nrow=2, padding=1)


def observe_written(writer, root, name, write):
    root.mkdir(parents=True, exist_ok=True)
    write(writer, root / name)
    raw = (root / name).read_bytes() if name.lower().endswith((".npy", ".nii")) else b""
    return [sorted(os.listdir(root)), _read(root / name), hashlib.blake2b(raw).hexdigest()]


def observe_refusal(writer, call):
    with pytest.raises(Exception) as got:
        call(writer)
    return [type(got.value).__name__, str(got.value)]


def observe_casts(writer):
    floats = {t: writer.cast(CAST_INPUT, t) for t in OUTPUT_DTYPES if t.startswith("float")}
    return [floats, writer.cast(CAST_INPUT[:-1], "int16")]


@pytest.mark.differential
@pytest.mark.parametrize("case", list(written_cases()), ids=lambda c: c[0])
def test_written_files_equal_the_frozen_owner_output(tmp_path, case):
    key, name, write = case
    assert digest(observe_written(PLANE, tmp_path / "p", name, write)) == frozen(key)


@pytest.mark.parametrize("index", range(len(REFUSALS)))
def test_refusals_equal_the_frozen_owner_refusals(tmp_path, monkeypatch, index):
    monkeypatch.chdir(tmp_path)
    assert digest(observe_refusal(PLANE, REFUSALS[index])) == frozen(f"refusal[{index}]")
    assert not list(tmp_path.iterdir())


def test_cast_equals_the_frozen_owner_cast():
    assert digest(observe_casts(PLANE)) == frozen("casts")


@pytest.mark.differential
def test_a_changed_value_fails_the_frozen_digest(tmp_path):
    key, name, write = next(iter(written_cases()))
    wrong = observe_written(PLANE, tmp_path / "p", name, write)
    wrong[1] = (wrong[1][0] + 1, *wrong[1][1:])
    assert digest(wrong) != frozen(key)


def test_the_names_and_provenance_keys_are_the_ones_the_owner_had():
    assert sorted(writer_formats()) == sorted(
        ["h5", "nifti", "nifti_gz", "npy", "npz", "png", "png_grid"]
    )
    record = writer_backend_provenance()
    assert set(record) == {
        "writer_backend",
        "native_formats",
        "nifti_gzip_level",
        "nifti_gzip_threads",
        "png_compression",
        "png_filter",
    }
    assert record["writer_backend"] == "native"
    assert (encoders.NIFTI_GZIP_LEVEL, encoders.NIFTI_GZIP_THREADS) == (1, 1)
    assert (encoders.PNG_COMPRESSION, encoders.PNG_FILTER) == ("fast", "adaptive")


@pytest.mark.parametrize(
    "name, fmt",
    [("a.nii.gz", "nifti_gz"), ("a.nii", "nifti"), ("a.png", "png"), ("a.h5", "h5"),
     ("a.npy", "npy"), ("a.npz", "npz"), ("X.NII.GZ", "nifti_gz")],
)  # fmt: skip
def test_the_suffix_names_the_format(name, fmt):
    assert format_for(name) == fmt


def test_an_unknown_suffix_raises_listing_the_known_ones():
    with pytest.raises(ValueError, match=r"\.nii\.gz"):
        format_for("a.tiff")


def test_a_method_refuses_a_format_it_does_not_write(tmp_path):
    with pytest.raises(ValueError, match="write_image"):
        PLANE.write_image(tmp_path / "a.nii.gz", np.zeros((2, 2), np.uint8))
    with pytest.raises(ValueError, match="write_arrays"):
        PLANE.write_arrays(tmp_path / "a.png", {"a": np.zeros(2)})
    assert not list(tmp_path.iterdir())


def test_the_dtypes_are_the_ones_the_schema_offers():
    offered = typing.get_args(OutputChannelSchema.model_fields["dtype"].annotation)
    assert sorted(OUTPUT_DTYPES) == sorted(offered)


def test_integers_round_then_clip_and_floats_cast():
    a = np.array([-1e6, -0.5, 0.5, 1.5, 1e6])
    np.testing.assert_array_equal(PLANE.cast(a, "int16"), [-32768, 0, 0, 2, 32767])
    np.testing.assert_array_equal(PLANE.cast(a, "uint16"), [0, 0, 0, 2, 65535])
    assert PLANE.cast(a[1:4], "float16").dtype == np.float16
    same = np.zeros(3, np.float32)
    assert PLANE.cast(same, "float32") is same


def test_complex_to_real_is_refused_and_unknown_dtypes_raise():
    with pytest.raises(ValueError, match="imaginary"):
        PLANE.cast(np.ones(3, np.complex64), "float32")
    with pytest.raises(ValueError, match="float64"):
        PLANE.cast(np.ones(3), "float64")


def test_a_bound_outside_the_input_dtype_raises_as_numpy_before_2_5_did():
    """numpy 2.5 stopped raising for ``clip(uint8, -32768, 32767)``; the writer keeps the refusal."""
    with pytest.raises(OverflowError, match="Python integer -32768 out of bounds for uint8"):
        PLANE.cast(np.zeros(2, np.uint8), "int16")


def test_a_nan_bound_for_an_integer_dtype_raises():
    with pytest.raises(ValueError, match="NaN has no int16 value"):
        PLANE.cast(CAST_INPUT, "int16")


@pytest.mark.differential
def test_a_volume_keeps_its_dtype(tmp_path):
    PLANE.write_volume(tmp_path / "v.nii", np.zeros((2, 3, 4), np.int16))
    assert nib.load(tmp_path / "v.nii").get_data_dtype() == np.int16


@pytest.mark.differential
def test_slice_last_moves_axes_and_affine_columns_together(tmp_path):
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    aff = np.diag([2.0, 3.0, 4.0, 1.0])
    PLANE.write_volume(tmp_path / "v.nii", a, aff, layout=VolumeLayout.SLICE_LAST)
    img = nib.load(tmp_path / "v.nii")
    np.testing.assert_array_equal(np.asarray(img.dataobj), a.transpose(1, 2, 0))
    np.testing.assert_array_equal(img.affine, aff[:, [1, 2, 0, 3]])
    assert img.shape == (3, 4, 2)


@pytest.mark.differential
def test_channel_last_keeps_the_affine(tmp_path):
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    PLANE.write_volume(tmp_path / "v.nii", a, np.diag([2.0, 3.0, 4.0, 1.0]), layout="channel_last")
    img = nib.load(tmp_path / "v.nii")
    np.testing.assert_array_equal(np.asarray(img.dataobj), np.moveaxis(a, 0, -1))
    np.testing.assert_array_equal(img.affine, np.diag([2.0, 3.0, 4.0, 1.0]))


def test_an_unknown_layout_raises(tmp_path):
    with pytest.raises(ValueError, match="vector"):
        PLANE.write_volume(tmp_path / "v.nii", np.zeros((2, 2, 2)), layout="vector")


def test_header_fields_on_a_headerless_format_raise(tmp_path):
    with pytest.raises(ValueError, match="no header"):
        PLANE.write_volume(tmp_path / "v.h5", np.zeros((2, 2, 2)), zooms=(1.0, 1.0, 1.0))


def test_float16_nifti_raises_and_leaves_nothing(tmp_path):
    with pytest.raises((TypeError, ValueError), match="float16"):
        PLANE.write_volume(tmp_path / "v.nii", np.zeros((2, 2, 2), np.float16))
    assert not list(tmp_path.iterdir())


def test_npy_holds_one_array(tmp_path):
    with pytest.raises(ValueError, match="exactly one"):
        PLANE.write_arrays(tmp_path / "a.npy", {"a": np.zeros(2), "b": np.zeros(2)})
    assert not list(tmp_path.iterdir())


@pytest.mark.differential
def test_upper_case_nii_gz_and_npy_are_written_under_their_own_names(tmp_path):
    PLANE.write_volume(tmp_path / "p.NPY", _vol())
    np.testing.assert_array_equal(np.load(tmp_path / "p.NPY"), _vol())
    PLANE.write_volume(tmp_path / "p.NII.GZ", _vol())
    back = nib.Nifti1Image.from_bytes(gzip.decompress((tmp_path / "p.NII.GZ").read_bytes()))
    np.testing.assert_array_equal(np.asanyarray(back.dataobj), _vol())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.NII.GZ", "p.NPY"]


_KINDS = {
    "v.nii.gz": lambda p, v: PLANE.write_volume(p, np.full((2, 2, 2), v, np.float32)),
    "v.nii": lambda p, v: PLANE.write_volume(p, np.full((2, 2, 2), v, np.float32)),
    "i.png": lambda p, v: PLANE.write_image(p, np.full((2, 2), v, np.uint8)),
    "g.png": lambda p, v: PLANE.write_image_grid(p, torch.full((1, 1, 2, 2), v / 255)),
    "a.h5": lambda p, v: PLANE.write_arrays(p, {"x": np.full(2, v)}),
    "a.npy": lambda p, v: PLANE.write_arrays(p, {"x": np.full(2, v)}),
    "a.npz": lambda p, v: PLANE.write_arrays(p, {"x": np.full(2, v)}),
}


@pytest.mark.parametrize("name", sorted(_KINDS))
def test_a_failed_write_keeps_the_previous_file_and_leaves_no_temp(name, tmp_path):
    target = tmp_path / name
    _KINDS[name](target, 1)
    before = target.read_bytes()
    with pytest.raises(OSError):
        _KINDS[name](target / "x" / name, 2)  # a file is not a directory
    assert target.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == [name]


def test_each_file_is_published_once(tmp_path, monkeypatch):
    real, seen = encoder_for("nifti_gz"), []

    def spy(path, payload):
        seen.append(path)
        real(path, payload)

    monkeypatch.setitem(registry._ENCODERS, "nifti_gz", spy)
    PLANE.write_volume(tmp_path / "w.nii.gz", _vol())
    assert seen == [str(tmp_path / "w.nii.gz")]
    assert [p.name for p in tmp_path.iterdir()] == ["w.nii.gz"]


def test_uncompressed_npz_bytes_equal_np_savez(tmp_path):
    arrays = {"psnr": np.arange(5.0), "ssim": np.ones(3, np.float32)}
    PLANE.write_arrays(tmp_path / "new.npz", arrays, compressed=False)
    np.savez(tmp_path / "old.npz", **arrays)
    assert (tmp_path / "new.npz").read_bytes() == (tmp_path / "old.npz").read_bytes()


@pytest.mark.parametrize("name", ["a.npy", "a.h5"])
def test_compressed_false_is_an_npz_option_only(tmp_path, name):
    with pytest.raises(ValueError, match="npz option"):
        PLANE.write_arrays(tmp_path / name, {"a": np.zeros(2)}, compressed=False)


@pytest.mark.parametrize("name", ["v.hdr", "v.img"])
def test_a_channel_volume_pair_writes_both_halves(tmp_path, name):
    PLANE.write_channel_volume(tmp_path / name, np.zeros((1, 2, 3, 4), np.int16), np.eye(4))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v.hdr", "v.img"]


@pytest.mark.parametrize(
    ("name", "shape", "match"),
    [("v.hdr.gz", (1, 2, 2, 2), "no writer for this suffix"),
     ("v.nii", (2, 2, 2), "C, X, Y, Z"),
     ("v.npy", (1, 2, 2, 2), "write_channel_volume writes")],
)  # fmt: skip
def test_a_channel_volume_refuses_what_it_does_not_write(tmp_path, name, shape, match):
    with pytest.raises(ValueError, match=match):
        PLANE.write_channel_volume(tmp_path / name, np.zeros(shape, np.float32), np.eye(4))
    assert list(tmp_path.iterdir()) == []


def test_a_payload_reads_back_as_written_and_a_failed_write_keeps_the_previous(tmp_path):
    path = tmp_path / "p.pt"
    stamp = PLANE.write_payload(path, {"t": torch.arange(4), "meta": {"k": "v"}})
    assert stamp["tensors"] == 1
    got = torch.load(path, weights_only=True)
    assert torch.equal(got["t"], torch.arange(4)) and got["meta"] == {"k": "v"}
    with pytest.raises(TypeError):
        PLANE.write_payload(path, {"bad": object()})
    assert torch.load(path, weights_only=True)["meta"] == {"k": "v"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.pt"]
    with pytest.raises(ValueError, match=r"\.pt files only"):
        PLANE.write_payload(tmp_path / "p.pth", {})


@pytest.mark.parametrize("shape", [(5, 7), (5, 7, 3), (5, 7, 4)])
def test_lossless_webp_decodes_to_the_input(tmp_path, shape):
    from tests.utils.pil_oracle import Image

    array = (np.random.default_rng(0).random(shape) * 255).astype(np.uint8)
    PLANE.write_lossless_webp(tmp_path / "a.webp", array)
    with Image.open(tmp_path / "a.webp") as im:
        got = np.asarray(im)
    assert np.array_equal(got if got.ndim == array.ndim else got[..., 0], array)


@pytest.mark.parametrize(("name", "dtype", "match"),
                         [("a.png", np.uint8, r"\.webp files only"), ("a.webp", np.uint16, "uint8")])  # fmt: skip
def test_lossless_webp_refuses_other_suffixes_and_dtypes(tmp_path, name, dtype, match):
    with pytest.raises(ValueError, match=match):
        PLANE.write_lossless_webp(tmp_path / name, np.zeros((2, 2), dtype))
    assert list(tmp_path.iterdir()) == []


def test_lossless_webp_max_size_shrinks_as_pillow_thumbnail(tmp_path):
    from tests.utils.pil_oracle import Image

    array = np.random.default_rng(1).integers(0, 256, (700, 2000, 3), dtype=np.uint8)
    PLANE.write_lossless_webp(tmp_path / "t.webp", array, max_size=(500, 2000))
    im = Image.fromarray(array)
    im.thumbnail((500, 2000))
    with Image.open(tmp_path / "t.webp") as got:
        assert np.array_equal(np.asarray(got), np.asarray(im))


def test_a_published_file_is_dropped_from_the_reader_cache(tmp_path, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(service_module.native, "reader_cache_invalidate", seen.append)
    PLANE.write_arrays(tmp_path / "a.h5", {"x": np.arange(2)})
    assert seen == [str(tmp_path / "a.h5")]
