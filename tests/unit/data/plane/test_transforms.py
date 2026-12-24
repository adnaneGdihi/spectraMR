"""Stock transforms against the frozen torchio goldens; the call protocol."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tests.unit.data.plane._cases import matches_golden, plane, subject

DETERMINISTIC = {
    "Crop": lambda t: t.Crop((2, 3, 1, 2, 0, 4)),
    "Pad": lambda t: t.Pad((2, 3, 1, 2, 0, 4)),
    "CropOrPad": lambda t: t.CropOrPad((16, 28, 16)),
    "ZNormalization": lambda t: t.ZNormalization(),
}


@pytest.mark.parametrize("name", sorted(DETERMINISTIC))
def test_meets_the_torchio_golden(name):
    got = DETERMINISTIC[name](plane)(subject(plane))
    assert matches_golden(f"transform:{name}", [got["image"].data, got["label"].data])


@pytest.mark.parametrize("mode", ["linear_ramp"])
def test_unported_pad_modes_raise(mode):
    with pytest.raises(NotImplementedError, match=mode):
        plane.Pad(1, padding_mode=mode)(subject(plane))


@pytest.mark.parametrize(("mode", "stat"), [("mean", np.mean), ("median", np.median)])
def test_statistic_pad_modes_fill_with_the_whole_image_statistic(mode, stat):
    t = torch.rand(1, 4, 5, 6, dtype=torch.float64)
    want = np.pad(t.numpy(), ((0, 0), (1, 1), (1, 1), (1, 1)), constant_values=stat(t.numpy()))
    np.testing.assert_allclose(plane.Pad(1, padding_mode=mode)(t).numpy(), want, rtol=0, atol=1e-6)


def test_the_input_kind_is_returned():
    t = torch.rand(1, 4, 4, 4)
    assert isinstance(plane.Flip(0)(t), torch.Tensor)
    assert isinstance(plane.Flip(0)(t.numpy()), np.ndarray)
    assert isinstance(plane.Flip(0)(plane.ScalarImage(tensor=t)), plane.ScalarImage)
    assert torch.equal(plane.Flip(0)(t), t.flip(1))
    with pytest.raises(TypeError):
        plane.Flip(0)([1, 2])


def test_include_exclude_and_keep():
    s = plane.Flip(0, include=["image"], keep={"image": "original"})(subject(plane))
    src = subject(plane)
    assert torch.equal(s["image"].data, src["image"].data.flip(1))
    assert torch.equal(s["label"].data, src["label"].data)
    assert torch.equal(s["original"].data, src["image"].data)


def test_a_python_subclass_runs_through_the_protocol_and_records_history():
    class Scale(plane.IntensityTransform):
        def __init__(self, factor, **kwargs):
            super().__init__(**kwargs)
            self.factor = factor
            self.args_names = ["factor"]

        def apply_transform(self, subject):
            for image in self.get_images(subject):
                image.set_data(image.data * self.factor)
            return subject

    s = subject(plane)
    out = Scale(3.0)(s)
    assert torch.equal(out["image"].data, s["image"].data * 3.0)
    assert torch.equal(out["label"].data, s["label"].data)
    assert out.applied_transforms[-1][0] == "Scale"
    assert isinstance(out.get_composed_history(), plane.Compose)


def test_p_zero_returns_the_input_and_a_non_4d_output_asserts():
    s = subject(plane)
    assert plane.Flip(0, p=0)(s) is s

    class Squash(plane.Transform):
        def apply_transform(self, subject):
            subject["image"]["data"] = subject["image"].data[0]
            return subject

    with pytest.raises(AssertionError):
        Squash()(s)


def test_lambda_keeps_the_python_callable():
    out = plane.Lambda(lambda x: x + 1, types_to_apply=["label"])(subject(plane))
    src = subject(plane)
    assert torch.equal(out["label"].data, src["label"].data + 1)
    assert torch.equal(out["image"].data, src["image"].data)


def test_random_crop_or_pad_draws_its_start_from_the_scope():
    with plane.draw_scope("r", seed=4):
        a = plane.CropOrPad((10, 10, 10), location="random")(subject(plane))
    with plane.draw_scope("r", seed=4):
        b = plane.CropOrPad((10, 10, 10), location="random")(subject(plane))
    assert a["image"].spatial_shape == (10, 10, 10)
    assert torch.equal(a["image"].data, b["image"].data)
    with pytest.raises(RuntimeError, match="draw_scope"):
        plane.CropOrPad((10, 10, 10), location="random")(subject(plane))


_STORED = [
    torch.float64, torch.float16, torch.bfloat16, torch.int64, torch.int32, torch.int16,
    torch.int8, torch.uint64, torch.uint32, torch.uint16, torch.uint8, torch.bool,
]  # fmt: skip
# name -> (operation, keeps float64): the promotion the removed Python helpers applied.
_INTENSITY = {
    "ZNormalization": (lambda: plane.ZNormalization(), False),
    "Gamma": (lambda: plane.Gamma(gamma=0.7), False),
    "BiasField": (lambda: plane.BiasField(coefficients=[0.1, -0.2, 0.05, 0.3], order=1), True),
    "Noise": (lambda: plane.Noise(mean=0.5, std=1.5, seed=1), True),
}


@pytest.mark.parametrize("dtype", _STORED, ids=str)
@pytest.mark.parametrize("name", sorted(_INTENSITY))
def test_intensity_promotes_the_stored_dtype_in_rust_as_tensor_float(name, dtype):
    build, keeps_f64 = _INTENSITY[name]
    g = torch.Generator().manual_seed(2)
    values = torch.rand((1, 8, 6, 4), generator=g) * 50 + 1
    # bool from a threshold, so ZNormalization sees a non-zero spread
    data = values > 25 if dtype == torch.bool else values.to(dtype)
    float_kept = data.dtype == torch.float32 or (keeps_f64 and data.dtype == torch.float64)
    promoted = data if float_kept else data.float()

    def run(tensor):
        return build()(plane.Subject(image=plane.ScalarImage(tensor=tensor)))["image"].data

    got, want = run(data), run(promoted)
    assert got.dtype == want.dtype
    assert torch.equal(got, want)


def _masked(tio, box):
    image = torch.rand((1, 24, 20, 16), generator=torch.Generator().manual_seed(3))
    mask = torch.zeros_like(image)
    if box is not None:
        (x0, y0, z0), (x1, y1, z1) = box
        mask[:, x0:x1, y0:y1, z0:z1] = 1
    return tio.Subject(image=tio.ScalarImage(tensor=image), mask=tio.LabelMap(tensor=mask))


_BOXES = [((2, 3, 4), (9, 8, 15)), ((18, 0, 1), (24, 6, 3)), ((11, 10, 7), (13, 11, 8))]
_TARGETS = [
    ("voxels", None),
    ("voxels", (7, 8, 9)),
    ("voxels", (30, 5, 16)),
    ("voxels", (6, None, 6)),
    ("mm", (10.5, 6, 7)),
]
