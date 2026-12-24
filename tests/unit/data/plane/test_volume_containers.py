"""Image, Subject, SubjectsDataset and the key constants as torchio defines them, on the plane.

Pins what the retired ``spectramr.data.volumes`` tests pinned beyond the frozen contract suite:
construction rules, queries, errors and the NIfTI write.
"""

import copy

import numpy as np
import pytest
import torch

import spectramr.data.plane as plane
from tests.utils import nifti_fixture as nii
from tests.utils.nibabel_oracle import nib

AFFINE = np.diag([2.0, 3.0, 4.0, 1.0])
AFFINE[:3, 3] = [1.0, 2.0, 3.0]


@pytest.fixture
def nifti(tmp_path):
    arr = np.arange(210, dtype=np.float32).reshape(5, 6, 7)
    nii.save(nii.Nifti1Image(arr, AFFINE), tmp_path / "t1.nii.gz")
    return tmp_path / "t1.nii.gz", arr


def test_a_path_image_is_lazy_and_reads_the_file(nifti):
    path, arr = nifti
    img = plane.ScalarImage(path)
    assert not img.is_loaded and img.shape == (1, 5, 6, 7) and not img.is_loaded
    assert img.spacing == (2.0, 3.0, 4.0) and img.orientation == ("R", "A", "S")
    assert np.array_equal(img.affine, AFFINE) and img.affine.dtype == np.float64
    assert img.data.dtype == torch.float32 and torch.equal(img.data[0], torch.from_numpy(arr))
    assert img.is_loaded and img.num_channels == 1 and img["stem"] == "t1"
    img.unload()
    assert not img.is_loaded and img.data.shape == (1, 5, 6, 7)


def test_a_tensor_image_defaults_and_holds_complex_data():
    z = torch.complex(torch.ones(2, 3, 4, 5), torch.zeros(2, 3, 4, 5))
    img = plane.ScalarImage(tensor=z)
    assert img.data.is_complex() and img.num_channels == 2
    assert np.array_equal(img.affine, np.eye(4)) and img.affine.dtype == np.float64
    assert img.spatial_shape == (3, 4, 5) and img.spacing == (1.0, 1.0, 1.0)
    assert not img.is_2d() and plane.ScalarImage(tensor=torch.zeros(1, 3, 4, 1)).is_2d()


def test_image_classes_types_and_the_type_argument():
    t = torch.zeros(1, 2, 2, 2)
    assert plane.ScalarImage(tensor=t).type == "intensity"
    assert plane.LabelMap(tensor=t).type == "label"
    assert isinstance(plane.LabelMap(tensor=t), plane.Image)
    assert plane.Image(tensor=t, type="label").type == "label"
    with pytest.raises(ValueError):
        plane.LabelMap(tensor=t, type="intensity")
    with pytest.raises(ValueError):
        plane.Image(tensor=t)
    with pytest.raises(ValueError):
        plane.Image(tensor=t, type="mask")


@pytest.mark.parametrize("bad", [torch.zeros(2, 2, 2), torch.zeros(1, 1, 2, 2, 2)])
def test_a_tensor_that_is_not_4d_raises(bad):
    with pytest.raises(ValueError):
        plane.ScalarImage(tensor=bad)


def test_image_construction_errors(tmp_path):
    t = torch.zeros(1, 2, 2, 2)
    with pytest.raises(ValueError):
        plane.ScalarImage()
    with pytest.raises(ValueError):
        plane.ScalarImage(tensor=t, data=1)
    with pytest.raises(FileNotFoundError):
        plane.ScalarImage(tmp_path / "missing.nii")
    with pytest.raises(ValueError):
        plane.ScalarImage(tensor=t, affine=np.eye(3))
    with pytest.raises(TypeError):
        plane.ScalarImage(tensor="x")


def test_a_bool_tensor_becomes_uint8_and_extra_keys_are_kept():
    img = plane.LabelMap(tensor=torch.ones(1, 2, 2, 2, dtype=torch.bool), note="x")
    assert img.data.dtype == torch.uint8 and img["note"] == "x"


def test_image_copy_shares_data_and_deepcopy_does_not():
    img = plane.ScalarImage(tensor=torch.zeros(1, 2, 2, 2), note="x")
    shallow, deep = copy.copy(img), copy.deepcopy(img)
    shallow.data.add_(1)
    assert img.data.max() == 1 and deep.data.max() == 0 and shallow["note"] == "x"


def test_several_paths_concatenate_their_channels(nifti):
    path, _ = nifti
    img = plane.ScalarImage([path, path])
    assert img.shape == (2, 5, 6, 7) and img.data.shape[0] == 2


def test_the_orientation_is_the_nibabel_axcodes():
    aff = np.array([[0, -2.0, 0, 5], [0, 0, 3.0, -4], [-1.5, 0, 0, 7], [0, 0, 0, 1]])
    img = plane.ScalarImage(tensor=torch.zeros(1, 2, 3, 4), affine=aff)
    assert img.orientation == nib.aff2axcodes(aff)
    assert img.orientation_str == "".join(nib.aff2axcodes(aff))


#: torchio's nibabel write: a 1-channel volume is 3-D with no intent, k channels are 5-D (…, 1, k) with intent 1007.
@pytest.mark.parametrize(
    ("channels", "intent", "shape"), [(1, 0, (4, 5, 6)), (3, 1007, (4, 5, 6, 1, 3))]
)
def test_save_writes_torchios_nifti_and_reads_back(tmp_path, channels, intent, shape):
    tensor = torch.rand(channels, 4, 5, 6)
    affine = np.diag([2.0, 1.5, 1.0, 1.0])
    plane.ScalarImage(tensor=tensor, affine=affine).save(tmp_path / "ours.nii.gz")
    written = nib.load(tmp_path / "ours.nii.gz")
    assert written.shape == shape and int(written.header["intent_code"]) == intent
    flat = np.asarray(written.dataobj).reshape(4, 5, 6, channels)
    assert np.array_equal(flat, tensor.permute(1, 2, 3, 0).numpy())
    back = plane.ScalarImage(tmp_path / "ours.nii.gz")
    assert torch.equal(back.data, tensor) and np.allclose(back.affine, affine)


def test_save_with_an_unknown_suffix_raises(tmp_path):
    with pytest.raises(ValueError):
        plane.ScalarImage(tensor=torch.zeros(1, 2, 2, 2)).save(tmp_path / "x.png")


def _subject(**extra):
    return plane.Subject(
        t1=plane.ScalarImage(tensor=torch.zeros(1, 4, 5, 6)),
        seg=plane.LabelMap(tensor=torch.zeros(1, 4, 5, 6)),
        **extra,
    )


def test_subject_order_attributes_and_dict_access():
    s = _subject(age=3)
    assert list(s.keys()) == ["t1", "seg", "age"] and s.age == 3 and s.t1 is s["t1"]
    assert len(s) == 2 and plane.Subject(dict(s))["age"] == 3
    with pytest.raises(AttributeError):
        _ = s.missing


def test_subject_requires_an_image_and_one_positional_mapping():
    with pytest.raises(TypeError):
        plane.Subject(age=3)
    with pytest.raises(ValueError):
        plane.Subject({}, {})


def test_subject_image_queries():
    s = _subject()
    assert s.get_images_names() == ["t1", "seg"]
    assert list(s.get_images_dict()) == ["t1"] and len(s.get_images(intensity_only=False)) == 2
    assert s.get_images(intensity_only=False, exclude=["t1"]) == [s["seg"]]
    assert s.get_first_image() is s["t1"] and s.get_image("seg") is s["seg"]
    assert s.spatial_shape == (4, 5, 6) and s.shape == (1, 4, 5, 6) and not s.is_2d()
    with pytest.raises(KeyError):
        _subject(age=3).get_image("age")


def test_subject_add_and_remove_image():
    s = _subject()
    s.add_image(plane.ScalarImage(tensor=torch.zeros(1, 4, 5, 6)), "t2")
    assert "t2" in s and s.t2 is s["t2"]
    s.remove_image("t2")
    assert "t2" not in s and not hasattr(s, "t2")
    with pytest.raises(ValueError):
        s.add_image(torch.zeros(1), "x")
    with pytest.raises(ValueError):
        s.add_image(plane.ScalarImage(tensor=torch.zeros(1, 4, 5, 6)), 3)


def test_subject_with_inconsistent_shapes_raises():
    s = _subject()
    s["extra"] = plane.ScalarImage(tensor=torch.zeros(1, 2, 2, 2))
    with pytest.raises(RuntimeError):
        s.check_consistent_spatial_shape()
    with pytest.raises(RuntimeError):
        _ = s.spatial_shape


def _subjects(n=3):
    return [
        plane.Subject(
            t1=plane.ScalarImage(tensor=torch.full((1, 4, 4, 4), float(i))),
            seg=plane.LabelMap(tensor=torch.zeros(1, 4, 4, 4)),
            name=f"s{i}",
            age=30 + i,
            score=0.5 * i,
        )
        for i in range(n)
    ]


def test_a_loader_batch_has_torchios_layout():
    batch = next(iter(plane.SubjectsLoader(plane.SubjectsDataset(_subjects()), batch_size=3)))
    assert set(batch) >= {"t1", "seg", "name", "age", "score"}
    assert tuple(batch["t1"]["data"].shape) == (3, 1, 4, 4, 4)
    assert batch["name"] == ["s0", "s1", "s2"]
    assert torch.equal(batch["age"], torch.tensor([30, 31, 32]))
    assert torch.equal(batch["score"], torch.tensor([0.0, 0.5, 1.0]))


def test_a_dataset_returns_copies_and_applies_its_transform():
    subjects = _subjects()
    ds = plane.SubjectsDataset(subjects, transform=lambda s: s)
    item = ds[1]
    assert item is not subjects[1] and item["name"] == "s1" and len(ds) == 3
    assert ds.dry_iter() is subjects


@pytest.mark.parametrize(
    ("args", "exc"), [(([],), ValueError), ((5,), TypeError), (([1],), TypeError)]
)
def test_a_dataset_rejects_bad_subject_lists(args, exc):
    with pytest.raises(exc):
        plane.SubjectsDataset(*args)


def test_a_dataset_rejects_a_non_callable_transform():
    with pytest.raises(ValueError, match="callable"):
        plane.SubjectsDataset(_subjects(), transform=3)  # ty: ignore[invalid-argument-type]  # wrong on purpose


def test_a_loader_takes_a_custom_collate():
    loader = plane.SubjectsLoader(plane.SubjectsDataset(_subjects()), batch_size=2, collate_fn=len)
    assert list(loader) == [2, 1]


def test_the_key_constants_are_torchios():
    assert (plane.constants.DATA, plane.constants.AFFINE, plane.constants.TYPE) == (
        "data",
        "affine",
        "type",
    )
    assert (plane.constants.PATH, plane.constants.STEM, plane.constants.LOCATION) == (
        "path",
        "stem",
        "location",
    )
    assert plane.constants.PROTECTED_KEYS == ("data", "affine", "type", "path", "stem")
    assert plane.constants.IMAGE_TYPES == ("intensity", "label", "sampling_map")


def _history_subject():
    return plane.Subject(t1=plane.ScalarImage(tensor=torch.rand(1, 6, 6, 6)))


def test_plain_transforms_record_their_name_and_arguments():
    out = plane.Compose([plane.Flip(axes=(0,)), plane.ZNormalization()])(_history_subject())
    assert [name for name, _ in out.applied_transforms] == ["Flip", "ZNormalization"]
    assert out.applied_transforms[0][1]["axes"] == (0,)


def test_random_transforms_record_their_resolved_child_only_and_a_skipped_draw_nothing():
    with plane.draw_scope("b2", seed=1):
        s = plane.RandomNoise(std=(0.1, 0.1), p=1)(_history_subject())
        skipped = plane.Flip(axes=(0,), p=0)(_history_subject())
    assert [n for n, _ in s.applied_transforms] == ["Noise"]
    assert type(s.history[-1]).__name__ == "Noise"
    assert skipped.applied_transforms == []


def test_history_replays_and_clear_history_empties_it():
    with plane.draw_scope("b2", seed=0):
        s = plane.RandomSpike(num_spikes=(2, 2), p=1)(_history_subject())
    assert len(s.history[-1].spikes_positions["t1"]) == 2
    assert len(s.get_composed_history().transforms) == 1
    s.clear_history()
    assert s.history == [] and s.applied_transforms == []
