"""Behaviours of the torchio transform, grid, sampler and queue API that the retired volumes tests pinned.

Expected values are closed forms or were recorded from torchio 1.2.1; nothing imports torchio.
"""

import numpy as np
import pytest
import torch

import spectramr.data.plane as plane

LOCATION = plane.LOCATION


def _subject(shape=(7, 9, 6), channels=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    affine = np.diag([1.0, 1.5, 2.0, 1.0])
    return plane.Subject(
        t1=plane.ScalarImage(tensor=torch.rand(channels, *shape, generator=g), affine=affine),
        seg=plane.LabelMap(
            tensor=torch.randint(0, 3, (1, *shape), generator=g).float(), affine=affine
        ),
    )


@pytest.fixture(autouse=True)
def _scope():
    with plane.draw_scope("b2", seed=11):
        yield


def test_flip_with_anatomical_axis_names_flips_the_named_voxel_axes():
    ref = _subject()
    # RandomFlip accepts axis names, but its annotation lists only ints.
    flip = plane.RandomFlip(axes=("LR", "AP"), flip_probability=1)  # ty: ignore[invalid-argument-type]
    out = flip(_subject())
    assert torch.equal(out["t1"].data, torch.flip(ref["t1"].data, (1, 2)))
    assert torch.equal(out["seg"].data, torch.flip(ref["seg"].data, (1, 2)))


def test_a_deterministic_flip_is_torch_flip_and_its_own_inverse():
    ref = _subject()
    once = plane.Flip(axes=(0, 2))(_subject())
    assert torch.equal(once["t1"].data, torch.flip(ref["t1"].data, (1, 3)))
    assert torch.equal(plane.Flip(axes=(0, 2))(once)["t1"].data, ref["t1"].data)


@pytest.mark.parametrize("dtype", [torch.float32, torch.int16, torch.complex64])
def test_flip_is_bitwise_torch_flip_on_a_permuted_layout(dtype):
    data = (torch.randn(5, 6, 7, 2, generator=torch.Generator().manual_seed(1)) * 30).to(dtype)
    data = data.permute(3, 0, 1, 2)
    out = plane.Flip(axes=(0, 2))(
        plane.Subject(t1=plane.ScalarImage(tensor=data, affine=np.eye(4)))
    )
    assert out["t1"].data.dtype == dtype and torch.equal(out["t1"].data, torch.flip(data, (1, 3)))


def test_znormalization_of_a_constant_image_raises():
    subject = plane.Subject(t1=plane.ScalarImage(tensor=torch.full((1, 4, 4, 4), 2.0)))
    with pytest.raises(RuntimeError, match="Standard deviation is 0"):
        plane.ZNormalization()(subject)


def test_znormalization_zero_std_options_reach_the_stage_and_its_history():
    def subject():
        return plane.Subject(t1=plane.ScalarImage(tensor=torch.full((1, 4, 4, 4), 2.0)))

    out = plane.ZNormalization(zero_std="add_eps", eps=1e-8)(subject())
    assert not out["t1"].data.any()
    ((name, args),) = out.applied_transforms
    assert (name, args["zero_std"], args["eps"]) == ("ZNormalization", "add_eps", 1e-8)
    assert not getattr(plane, name)(**args)(subject())["t1"].data.any()
    for bad in ({"zero_std": "zeros"}, {"zero_std": "add_eps"}, {"eps": 1e-8}):
        with pytest.raises(ValueError, match="zero_std"):
            plane.ZNormalization(**bad)(subject())


def test_znormalization_without_a_mask_equals_an_all_voxel_mask():
    data = torch.rand(2, 5, 6, 7, generator=torch.Generator().manual_seed(2)) * 4 - 1
    plain = plane.ZNormalization()(plane.Subject(t1=plane.ScalarImage(tensor=data.clone())))
    masked = plane.ZNormalization(masking_method=lambda x: torch.ones_like(x, dtype=torch.bool))(
        plane.Subject(t1=plane.ScalarImage(tensor=data.clone()))
    )
    assert torch.equal(plain["t1"].data, masked["t1"].data)


def _lambda_subject():
    return plane.Subject(
        t1=plane.ScalarImage(
            tensor=torch.rand(1, 3, 4, 5, generator=torch.Generator().manual_seed(1))
        ),
        seg=plane.LabelMap(tensor=torch.ones(1, 3, 4, 5)),
    )


@pytest.mark.parametrize(
    ("types", "t1_changed", "seg_changed"),
    [(None, True, True), (["intensity"], True, False), (["label"], False, True)],
)
def test_lambda_applies_to_the_image_types_asked_for(types, t1_changed, seg_changed):
    ref, out = (
        _lambda_subject(),
        plane.Lambda(lambda x: x * 2 + 1, types_to_apply=types)(_lambda_subject()),
    )
    assert torch.equal(out["t1"].data, ref["t1"].data * 2 + 1) == t1_changed
    assert torch.equal(out["seg"].data, ref["seg"].data * 2 + 1) == seg_changed


@pytest.mark.parametrize("bad", [lambda x: 1, lambda x: x[0]])
def test_lambda_with_a_non_tensor_or_wrong_ndim_result_raises(bad):
    with pytest.raises(ValueError):
        plane.Lambda(bad)(_lambda_subject())


def _add(value):
    class Add(plane.IntensityTransform):
        def apply_transform(self, subject):
            for image in self.get_images(subject):
                image.set_data(image.data + value)
            return subject

    return Add


def _small():
    t = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    return plane.Subject(
        a=plane.ScalarImage(tensor=t),
        b=plane.ScalarImage(tensor=t.clone()),
        seg=plane.LabelMap(tensor=t > 5),
    )


def test_compose_applies_in_order_and_supports_a_mapping_and_indexing():
    mul = type(
        "Mul",
        (plane.IntensityTransform,),
        {
            "apply_transform": lambda self, s: (
                [i.set_data(i.data * 2) for i in self.get_images(s)],
                s,
            )[1]
        },
    )
    add = _add(1)
    s = _small()
    out = plane.Compose([add(), mul()])(s)
    assert torch.equal(out["a"].data, (s["a"].data + 1) * 2)
    named = plane.Compose({"x": add(), "y": mul()})
    assert isinstance(named["y"], mul) and len(named) == 2
    with pytest.raises(TypeError):
        plane.Compose([add()])["x"]
    with pytest.raises(TypeError):
        plane.Compose([1])  # ty: ignore[invalid-argument-type]  # wrong on purpose


def test_one_of_rejects_zero_total_probability():
    with pytest.raises(ValueError):
        plane.OneOf({_add(1)(): 0})


def test_an_intensity_transform_skips_labels_and_a_spatial_one_sees_all_images():
    s = _small()

    class Spy(plane.SpatialTransform):
        def apply_transform(self, subject):
            return subject

    out = _add(1)()(s)
    assert torch.equal(out["seg"].data, s["seg"].data)
    assert len(Spy().get_images(s)) == 3


def _grid_subject(shape=(9, 7, 12)):
    aff = np.diag([1.0, 2.0, 3.0, 1.0])
    return plane.Subject(t1=plane.ScalarImage(tensor=torch.rand(1, *shape), affine=aff))


@pytest.mark.parametrize("overlap", [(0, 0, 0), (2, 0, 4)])
def test_grid_patches_are_crops_at_their_location_with_a_moved_origin(overlap):
    s = _grid_subject()
    g = plane.GridSampler(s, (4, 4, 6), overlap)
    assert len(g) == len(g.locations)
    for i in range(len(g)):
        i0, j0, k0, i1, j1, k1 = (int(v) for v in g[i][LOCATION])
        assert torch.equal(g[i]["t1"].data, s["t1"].data[:, i0:i1, j0:j1, k0:k1])
        assert g[i]["t1"].origin == (float(i0), 2.0 * j0, 3.0 * k0)


def test_grid_padding_extends_the_volume_by_half_the_overlap():
    g = plane.GridSampler(_grid_subject(), 4, (2, 2, 2), padding_mode="reflect")
    assert g.subject.spatial_shape == (11, 9, 14)
    assert g.subject["t1"].origin == (-1.0, -2.0, -3.0)


def test_grid_call_matches_indexing_and_rejects_num_patches():
    g = plane.GridSampler(_grid_subject(), 4, (2, 2, 2))
    assert [p[LOCATION].tolist() for p in g()] == [g[i][LOCATION].tolist() for i in range(len(g))]
    with pytest.raises(ValueError):
        list(g(num_patches=2))


@pytest.mark.parametrize(("patch", "overlap"), [(4, (1, 0, 0)), (4, (4, 0, 0)), (20, 0)])
def test_grid_invalid_sizes_raise(patch, overlap):
    with pytest.raises(ValueError):
        plane.GridSampler(_grid_subject(), patch, overlap)


def test_uniform_patches_are_crops_of_the_source_at_their_location():
    data = torch.rand(1, 7, 9, 11, generator=torch.Generator().manual_seed(0))
    s = plane.Subject(t1=plane.ScalarImage(tensor=data))
    for p in plane.UniformSampler((3, 4, 5))(s, 25):
        i0, j0, k0, i1, j1, k1 = (int(v) for v in p[LOCATION])
        assert (i1 - i0, j1 - j0, k1 - k0) == (3, 4, 5)
        assert torch.equal(p["t1"].data, data[:, i0:i1, j0:j1, k0:k1])


def test_the_unbounded_sampler_generator_and_patch_size_validation():
    s = plane.Subject(t1=plane.ScalarImage(tensor=torch.rand(1, 7, 9, 11)))
    gen = plane.UniformSampler(3)(s)
    assert [next(gen)[LOCATION].shape for _ in range(3)] == [torch.Size([6])] * 3
    with pytest.raises(ValueError):
        plane.PatchSampler((0, 1, 1))
    with pytest.raises(ValueError):
        plane.PatchSampler((1, 2))
    with pytest.raises(RuntimeError):
        plane.UniformSampler(8)(
            plane.Subject(t1=plane.ScalarImage(tensor=torch.rand(1, 7, 7, 7))), 1
        )


def _queue(max_length=6, spv=2, **kw):
    subjects = [
        plane.Subject(t1=plane.ScalarImage(tensor=torch.rand(1, 8, 8, 8)), name=f"s{i}")
        for i in range(3)
    ]
    kw.setdefault("shuffle_subjects", False)
    kw.setdefault("shuffle_patches", False)
    return plane.Queue(
        plane.SubjectsDataset(subjects), max_length, spv, plane.UniformSampler((4, 4, 4)), **kw
    )


def test_queue_attributes_memory_and_repr_are_torchios():
    q = _queue()
    assert (q.num_subjects, q.num_patches, q.iterations_per_epoch) == (3, 0, 6)
    assert (q.get_max_memory(), q.get_max_memory_pretty()) == (1536, "1.5 KiB")
    assert repr(q) == (
        "Queue(max_length=6, num_subjects=3, num_patches=0, samples_per_volume=2, "
        "iterations_per_epoch=6)"
    )
    q.max_length = 1
    assert q.get_max_memory_pretty() == "256 Bytes"
    q.max_length = 10_000
    assert q.get_max_memory_pretty() == "2.4 MiB"


def test_queue_too_small_for_one_volume_raises_a_clear_error():
    loader = plane.SubjectsLoader(_queue(max_length=2, spv=4), batch_size=1, num_workers=0)
    with pytest.raises(ValueError, match="cannot hold"):
        list(loader)


def test_iterating_a_queue_directly_raises_instead_of_hanging():
    with pytest.raises(TypeError, match="loader"):
        iter(_queue())


def test_shuffling_subjects_with_a_subject_sampler_is_rejected():
    q = _queue()
    ds = plane.SubjectsDataset([next(iter(q.subjects_dataset.dry_iter()))])
    with pytest.raises(ValueError, match="subject sampler"):
        plane.Queue(
            ds,
            2,
            2,
            plane.UniformSampler(4),
            subject_sampler=torch.utils.data.SequentialSampler(ds),
        )


def _offset_subject():
    aff = np.diag([2.0, 3.0, 4.0, 1.0])
    aff[:3, 3] = (10, 20, 30)
    data = torch.arange(5 * 6 * 7, dtype=torch.float32).reshape(1, 5, 6, 7)
    return data, plane.Subject(
        t1=plane.ScalarImage(tensor=data, affine=aff),
        seg=plane.LabelMap(tensor=(data > 50).float(), affine=aff),
    )


def test_crop_pad_and_crop_or_pad_move_the_origin_as_torchio_does():
    data, s = _offset_subject()
    cropped = plane.Crop((1, 2, 2, 2, 3, 2))(s)
    assert torch.equal(cropped["t1"].data, data[:, 1:3, 2:4, 3:5])
    assert tuple(float(v) for v in cropped["t1"].origin) == (12.0, 26.0, 42.0)
    assert tuple(float(v) for v in s["t1"].origin) == (10.0, 20.0, 30.0)
    padded = plane.Pad((1, 1, 2, 0, 0, 3), padding_mode=7)(s)
    assert (
        tuple(padded["t1"].shape) == (1, 7, 8, 10) and float(padded["t1"].data[0, 0, 0, 0]) == 7.0
    )
    assert tuple(float(v) for v in padded["seg"].origin) == (8.0, 14.0, 30.0)
    centred = plane.CropOrPad((3, 8, 7))(s)
    assert tuple(centred["t1"].shape) == (1, 3, 8, 7)
    assert tuple(float(v) for v in centred["t1"].origin) == (12.0, 17.0, 30.0)


def test_a_scalar_noise_mean_is_a_range_not_an_offset():
    # mean=5 means U(-5, 5); a fixed offset of 5 would move every voxel by exactly 5.
    ref = _subject((5, 7, 9))
    out = plane.RandomNoise(mean=5, std=0)(_subject((5, 7, 9)))
    shift = (out["t1"].data - ref["t1"].data).flatten()
    assert shift.std().item() < 1e-5 and abs(shift[0].item() - 5.0) > 1e-3


def test_the_gamma_transform_leaves_labels_and_its_input_alone():
    s, before = _subject((5, 7, 9)), _subject((5, 7, 9))
    out = plane.RandomGamma(log_gamma=(0.5, 0.5))(s)
    assert torch.equal(out["seg"].data, before["seg"].data)
    assert torch.equal(s["t1"].data, before["t1"].data) and not torch.equal(
        out["t1"].data, before["t1"].data
    )


@pytest.mark.parametrize("percentiles", [(0, 100), (2, 98)])
def test_rescale_without_a_mask_equals_an_all_voxel_mask(percentiles):
    t = torch.rand(2, 5, 7, 9, generator=torch.Generator().manual_seed(4)) * 3 - 1
    plain = plane.RescaleIntensity(percentiles=percentiles)(
        plane.Subject(t1=plane.ScalarImage(tensor=t.clone()))
    )
    masked = plane.RescaleIntensity(
        percentiles=percentiles, masking_method=lambda x: torch.ones_like(x, dtype=torch.bool)
    )(plane.Subject(t1=plane.ScalarImage(tensor=t.clone())))
    assert torch.equal(plain["t1"].data, masked["t1"].data)


def test_parse_probability_rejects_values_outside_zero_one():
    assert plane.Transform.parse_probability(0.5) == 0.5
    with pytest.raises(ValueError):
        plane.Transform.parse_probability(2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16, torch.uint8])
@pytest.mark.parametrize(
    "mode", ["constant", "maximum", "minimum", "reflect", "edge", "wrap", "symmetric", 3]
)
def test_pad_is_bitwise_np_pad(dtype, mode):
    data = (torch.rand(2, 4, 5, 6, generator=torch.Generator().manual_seed(2)) * 30).to(dtype)
    widths = ((0, 0), (2, 1), (0, 3), (1, 2))
    if isinstance(mode, int):
        want = np.pad(data.numpy(), widths, mode="constant", constant_values=mode)
    elif mode in ("maximum", "minimum"):  # one constant over the whole image
        stat = data.numpy().max() if mode == "maximum" else data.numpy().min()
        want = np.pad(data.numpy(), widths, mode="constant", constant_values=stat)
    else:
        want = np.pad(data.numpy(), widths, mode=mode)
    got = plane.Pad((2, 1, 0, 3, 1, 2), padding_mode=mode)(data)
    assert got.dtype == dtype and torch.equal(got, torch.from_numpy(want))
