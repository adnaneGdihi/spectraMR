"""IO strategies on the Rust readers: DICOM, TWIX, MetaImage, NRRD and PNG against library oracles."""

import numpy as np
import pytest
import torch

from spectramr.data import precision
from spectramr.data.io_strategies import DicomStrategy
from spectramr.data.precision import PrecisionPlan
from tests.utils.pydicom_oracle import require_pydicom
from tests.utils.sitk_oracle import require_sitk

pytestmark = pytest.mark.differential

pytest.importorskip("spectramr_io")
require_pydicom()


@pytest.fixture
def series(tmp_path):
    from spectramr_io.testing import dicom
    folder = tmp_path / "series"
    dicom.stack(folder)
    return folder


def _load(path, metadata=None):
    return DicomStrategy().load(str(path), metadata)


def _library(folder, mode="single"):
    """pydicom's series, ordered by InstanceNumber and rescaled in the compute float, as ``(1, D, H, W)``."""
    pydicom = require_pydicom()
    compute, held = {
        "single": (np.float32, torch.float32),
        "header": (np.float32, torch.float32),
        "double": (np.float64, torch.float64),
        "half": (np.float32, torch.float16),
    }[mode]
    datasets = sorted(
        (pydicom.dcmread(str(f)) for f in folder.iterdir()), key=lambda d: int(d.InstanceNumber)
    )
    # DSfloat is not a weak Python float to NumPy, so cast the tags or the product is float64.
    slices = [
        d.pixel_array.astype(compute) * compute(getattr(d, "RescaleSlope", 1.0))
        + compute(getattr(d, "RescaleIntercept", 0.0))
        for d in datasets
    ]
    return torch.from_numpy(np.stack(slices)).to(held)[None]


def test_series_matches_the_pydicom_path(series):
    native = _load(series)
    library = _library(series)
    assert native["data"].shape == library.shape == (1, 6, 9, 7)
    assert native["data"].dtype == library.dtype == torch.float32
    assert torch.equal(native["data"], library)


def test_stated_differences_affine_and_metadata(series):
    native = _load(series)
    assert native["metadata"]["frame"] == "LPS" and native["metadata"]["affine_from_header"]
    assert np.allclose(np.linalg.norm(native["affine"][:3, :3], axis=0), (0.9375, 0.8, 2.5))


def test_one_slice_and_one_file_layouts(series):
    full = _load(series)["data"]
    one = _load(series, {"slice_index": 2})["data"]
    assert one.shape == (1, 1, 9, 7) and torch.equal(one[0, 0], full[0, 2])
    file = _load(sorted(series.iterdir())[0])
    assert file["data"].shape == (1, 9, 7) and not file["metadata"]["affine_from_header"]
    with pytest.raises(IndexError):
        _load(series, {"slice_index": -1})


@pytest.mark.parametrize(("mode", "held"), [("double", torch.float64), ("half", torch.float16)])
def test_precision_plan_applies(series, mode, held):
    precision.configure_precision(PrecisionPlan(mode))
    try:
        assert _load(series)["data"].dtype == held
    finally:
        precision.configure_precision(PrecisionPlan())


def test_rescale_is_applied_once(tmp_path):
    from spectramr_io.testing import dicom
    folder = tmp_path / "scaled"
    dicom.stack(folder, RescaleSlope="2", RescaleIntercept="-5")
    assert torch.equal(_load(folder)["data"], _library(folder))


def test_slices_follow_the_geometry_not_the_instance_number(tmp_path):
    from spectramr_io.testing import dicom
    folder = tmp_path / "reversed"
    dicom.stack(folder, instances=[6, 5, 4, 3, 2, 1])
    native = _load(folder)["data"]
    library = _library(folder)
    assert not torch.equal(native, library)
    assert torch.equal(native, library.flip(1))


@pytest.mark.parametrize("tag", [{"RescaleSlope": "2"}, {"RescaleIntercept": "-5"}])
def test_a_lone_rescale_tag_is_applied(tmp_path, tag):
    from spectramr_io.testing import dicom
    folder = tmp_path / "lone"
    dicom.stack(folder, **tag)
    native = _load(folder)
    assert torch.equal(native["data"], _library(folder))
    assert native["metadata"]["scaling_applied"]


@pytest.mark.parametrize(
    ("mode", "held"),
    [("single", torch.float32), ("double", torch.float64), ("half", torch.float16)],
)
def test_rescale_in_every_precision_equals_pydicom(tmp_path, mode, held):
    from spectramr_io.testing import dicom
    folder = tmp_path / "scaled"
    dicom.stack(folder, RescaleSlope="0.1", RescaleIntercept="-0.3")
    precision.configure_precision(PrecisionPlan(mode))
    try:
        native = _load(folder)["data"]
    finally:
        precision.configure_precision(PrecisionPlan())
    library = _library(folder, mode)
    assert native.dtype == library.dtype == held
    if mode != "single":
        assert torch.equal(native, library)
        return
    # Owner ruling 2026-12-19: float32 is bounded, not bitwise. Measured over slopes
    # {1, 2, 0.1, 0.5, -1, -0.25, 3.7, 0.001, 123.456, -7.3} x intercepts {0, -5, -0.3, 1024,
    # -1024.5, 0.1, 7, -3000} x 3 series: at most 2.0 ulps of max(|slope x|, |intercept|, |out|).
    slope_x = _library(folder, "double") + 0.3  # the intercept is -0.3
    scale = slope_x.abs().maximum(library.double().abs()).clamp(min=0.3)
    ulp = torch.from_numpy(np.spacing(scale.float().numpy())).double()
    err = ((native.double() - library.double()).abs() / ulp).max()
    assert err <= 2.0, f"{float(err)} float32 ulps of the operands; the measured bound is 2.0"


@pytest.mark.parametrize("tags", [{}, {"RescaleSlope": "2", "RescaleIntercept": "-5"}])
def test_header_precision_holds_float32(tmp_path, tags):
    from spectramr_io.testing import dicom
    folder = tmp_path / "header"
    dicom.stack(folder, **tags)
    precision.configure_precision(PrecisionPlan("header"))
    try:
        native = _load(folder)["data"]
    finally:
        precision.configure_precision(PrecisionPlan())
    library = _library(folder, "header")
    assert native.dtype == library.dtype == torch.float32
    assert torch.equal(native, library)


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        _load(tmp_path / "absent")


def test_twix_strategy_returns_the_written_lines(tmp_path):
    from spectramr_io.testing import twix as synth

    from spectramr.data.io_strategies import TwixStrategy

    lines = [synth.imaging(2, 8, seed=s) for s in (10, 11, 12)]
    path = tmp_path / "m.dat"
    synth.write_twix(path, [[*lines, synth.Line(flags=("acqend",))]], vd=True)
    out = TwixStrategy().load(str(path), {"tag": 1})
    assert out.keys() == {"data", "kspace", "line_indices", "loop_counters", "header", "metadata"}
    assert out["kspace"].dtype == torch.complex64
    assert torch.equal(out["kspace"], torch.from_numpy(np.stack([ln.data for ln in lines])))
    assert out["line_indices"].tolist() == [ln.counters[0] for ln in lines]
    counters = np.stack(list(out["loop_counters"].values()), axis=1)
    assert counters.tolist() == [list(ln.counters) for ln in lines]
    assert out["header"]["version"] == "vd" and out["header"]["vendor"] == "Siemens"
    assert out["metadata"] == {
        "tag": 1,
        "format": "twix",
        "twix_version": "vd",
        "n_measurements": 1,
        "source_path": str(path),
    }


def test_twix_vb_is_refused(tmp_path):
    from spectramr_io.testing import twix as synth

    from spectramr.data.io_strategies import TwixStrategy

    path = tmp_path / "vb.dat"
    synth.write_twix(path, [[synth.imaging(2, 8, seed=1), synth.Line(flags=("acqend",))]], vd=False)
    with pytest.raises(NotImplementedError):
        TwixStrategy().load(str(path))


@pytest.mark.differential
@pytest.mark.parametrize("suffix", [".mha", ".nrrd"])
@pytest.mark.parametrize(("pixel", "held"), [("float32", torch.float32), ("int16", torch.float32)])
def test_itk_volumes_load_as_simpleitk_reads_them(tmp_path, suffix, pixel, held):
    sitk = require_sitk()
    from spectramr.data.io_strategies import AutoDetectStrategy, IOStrategyFactory

    array = (np.random.default_rng(0).random((4, 6, 5)) * 100).astype(pixel)
    image = sitk.GetImageFromArray(array)
    image.SetSpacing((0.8, 0.9, 2.5))
    image.SetOrigin((-10.0, 4.0, 7.5))
    path = tmp_path / f"v{suffix}"
    sitk.WriteImage(image, str(path))
    native = AutoDetectStrategy().load(str(path))
    assert native["data"].shape == (1, 4, 6, 5) and native["data"].dtype == held
    assert torch.equal(native["data"][0], torch.from_numpy(array).to(held))
    read_back = sitk.ReadImage(str(path))
    want = np.eye(4)
    want[:3, :3] = np.asarray(read_back.GetDirection()).reshape(3, 3) * np.asarray(
        read_back.GetSpacing()
    )
    want[:3, 3] = read_back.GetOrigin()
    assert np.allclose(native["affine"], want, atol=1e-9)
    one = IOStrategyFactory.get("nrrd").load(str(path), {"slice_index": 2})["data"]
    assert torch.equal(one[0], native["data"][0, 2])


@pytest.mark.parametrize("kind", ["gray8", "rgb", "gray16", "palette"])
def test_grayscale_png_loader_equals_pillow_for_every_kind(tmp_path, kind):
    from spectramr.data.index.image_volume_utils import load_grayscale_png
    from tests.utils.pil_oracle import Image

    r = np.random.default_rng(0)
    if kind == "rgb":
        image = Image.fromarray(r.integers(0, 255, (12, 10, 3), dtype=np.uint8))
    elif kind == "gray16":
        image = Image.fromarray(r.integers(0, 65535, (12, 10), dtype=np.uint16))
    else:
        image = Image.fromarray(r.integers(0, 255, (12, 10), dtype=np.uint8))
        image = image.convert("P") if kind == "palette" else image
    path = tmp_path / f"{kind}.png"
    image.save(path)
    native = load_grayscale_png(path)
    pillow = torch.from_numpy(np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0)
    assert native.shape == (1, 12, 10) and native.dtype == torch.float32
    assert torch.equal(native[0], pillow)
