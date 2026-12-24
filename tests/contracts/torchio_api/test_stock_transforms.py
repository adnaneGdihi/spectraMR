"""The stock transforms the code base uses, against independent torch/numpy oracles."""

import pytest
import torch
import torch.nn.functional as F

from tests.contracts.torchio_api._helpers import ramp, subject


def data(s, key="a"):
    return s[key].data


def test_crop_takes_ini_fin_per_axis(tio):
    t = ramp()
    out = tio.Crop((1, 1, 0, 2, 0, 0))(subject(tio))
    assert torch.equal(data(out), t[:, 1:4, 0:4, :])


def test_pad_takes_ini_fin_per_axis_with_zeros(tio):
    out = tio.Pad((1, 1, 0, 2, 0, 0))(subject(tio))
    assert torch.equal(data(out), F.pad(ramp(), (0, 0, 0, 2, 1, 1)))


def test_integer_crop_and_pad_apply_to_every_side(tio):
    assert tuple(tio.Crop(1)(subject(tio)).spatial_shape) == (3, 4, 5)
    assert tuple(tio.Pad(1)(subject(tio)).spatial_shape) == (7, 8, 9)


def test_crop_or_pad_centres_even_differences(tio):
    out = data(tio.CropOrPad((3, 8, 7))(subject(tio)))
    expected = F.pad(ramp()[:, 1:4], (0, 0, 1, 1))
    assert torch.equal(out, expected)


def test_crop_or_pad_puts_the_odd_voxel_on_the_start_side(tio):
    # Crop 6 -> 5 removes the first row; pad 7 -> 10 adds 2 before and 1 after.
    out = data(tio.CropOrPad((5, 5, 10))(subject(tio)))
    expected = F.pad(ramp()[:, :, 1:], (2, 1))
    assert torch.equal(out, expected)


def test_resize_gives_the_target_shape_and_keeps_a_constant(tio):
    s = subject(tio, torch.full((1, 6, 6, 6), 3.0))
    out = data(tio.Resize((9, 9, 9))(s))
    assert tuple(out.shape) == (1, 9, 9, 9) and out.std() == 0 and out.mean() == 3


def test_resample_scales_spacing_floors_the_shape_and_keeps_labels(tio):
    out = tio.Resample(2)(subject(tio))
    assert tuple(out.spacing) == (2.0, 2.0, 2.0) and tuple(out.spatial_shape) == (2, 3, 3)
    assert torch.equal(data(tio.Resample(1)(subject(tio))), ramp())
    labels = (torch.arange(216).reshape(1, 6, 6, 6) % 3).float()
    lab = tio.Subject(seg=tio.LabelMap(tensor=labels))
    assert set(tio.Resample(2)(lab)["seg"].data.unique().tolist()) <= {0.0, 1.0, 2.0}


def test_z_normalization_uses_the_unbiased_standard_deviation(tio):
    out = data(tio.ZNormalization()(subject(tio)))
    assert abs(float(out.mean())) < 1e-6 and abs(float(out.std()) - 1.0) < 1e-6


def test_random_noise_is_reproducible_under_the_global_torch_seed(tio):
    torch.manual_seed(1)
    a = data(tio.RandomNoise(std=0.5)(subject(tio)))
    torch.manual_seed(1)
    b = data(tio.RandomNoise(std=0.5)(subject(tio)))
    assert torch.equal(a, b) and not torch.equal(a, ramp())


def test_random_noise_tuple_arguments_are_ranges_so_equal_ends_are_constant(tio):
    out = data(tio.RandomNoise(mean=(0.5, 0.5), std=(0, 0))(subject(tio)))
    assert torch.allclose(out, ramp() + 0.5)


def test_probability_zero_is_identity_and_copy_false_returns_the_input(tio):
    s = subject(tio)
    assert torch.equal(data(tio.RandomNoise(std=0.3, p=0)(s)), ramp())
    keep = subject(tio)
    assert tio.CropOrPad((3, 3, 3), copy=False)(keep) is keep


def test_default_copy_leaves_the_input_untouched(tio):
    s = subject(tio)
    tio.CropOrPad((3, 3, 3))(s)
    assert tuple(s.spatial_shape) == (5, 6, 7)


def test_compose_applies_transforms_in_list_order(tio):
    a, b = tio.Pad(1), tio.Crop((2, 0, 0, 0, 0, 0))
    both = data(tio.Compose([a, b])(subject(tio)))
    assert torch.equal(both, data(b(a(subject(tio)))))
    # Same output shape in either order, different content: only a true ordering test catches a swap.
    swapped = data(tio.Compose([b, a])(subject(tio)))
    assert both.shape == swapped.shape and not torch.equal(both, swapped)


def test_one_of_applies_exactly_one_candidate(tio):
    shapes = {(3, 4, 5), (7, 8, 9)}
    torch.manual_seed(3)
    out = tio.OneOf({tio.Crop(1): 1, tio.Pad(1): 1})(subject(tio))
    assert tuple(out.spatial_shape) in shapes


def test_custom_intensity_transform_runs_through_apply_transform(tio):
    class Double(tio.IntensityTransform):
        def apply_transform(self, subject):
            for image in self.get_images(subject):
                image.set_data(image.data * 2)
            return subject

    assert float(data(Double()(subject(tio))).max()) == 2 * float(ramp().max())
    assert float(data(Double(p=0)(subject(tio))).max()) == float(ramp().max())


@pytest.mark.parametrize("bad_kwargs", [{"std": (-1, 0)}])
def test_random_noise_rejects_a_negative_std_range(tio, bad_kwargs):
    with pytest.raises(ValueError):
        tio.RandomNoise(**bad_kwargs)
