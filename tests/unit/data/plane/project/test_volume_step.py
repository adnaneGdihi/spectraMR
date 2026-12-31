"""The item form and the device-batch form of every volume step give one result, and each step
refuses what it cannot do."""

import numpy as np
import pytest
import torch

from spectramr.data.chain.registry import get_transform
from spectramr.data.plane.image import LabelMap, ScalarImage
from spectramr.data.plane.project import BrainExtraction, RegisterToReference
from spectramr.data.plane.project.traced_compose import TracedCompose
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.validate import plane_table
from tests.unit.data.plane.project import _series_route as route
from tests.unit.data.plane.project._volume_steps import STEPS, batch, sample, subject
from tests.utils import nifti_fixture as nii


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> str:
    at = route.affine()
    at[:3, 3] += 2
    path = tmp_path_factory.mktemp("template") / "t1.nii"
    nii.save(nii.Nifti1Image(route.small_head(), at), str(path))
    return str(path)


def make(name, template_path=None, /, **kwargs):
    kwargs = {**STEPS[name], **kwargs}
    if name == "normalise_to_template" and kwargs["template"] == "{template}":
        kwargs["template"] = template_path
    return get_transform(name).cls(**kwargs)


@pytest.mark.parametrize("name", sorted(STEPS))
def test_a_batch_gives_what_each_item_gives(name, template):
    step, given = make(name, template), batch(name)
    out = step.apply_device_batch(given, given)
    for n in range(2):
        item = step(subject(name, n))
        for key in {*sample(name)[0], *get_transform(name).produces, "b_vectors"} & {*out}:
            got = out[key]["data"][n] if isinstance(out[key], dict) else out[key][n]
            want = item[key].data if isinstance(out[key], dict) else item[key]
            assert torch.equal(got, want), key
            if isinstance(out[key], dict):
                np.testing.assert_allclose(out[key]["affine"][n], item[key].affine)
                assert out[key]["type"][n] == item[key]["type"]
        assert not torch.equal(out["input"]["data"][n], given["input"]["data"][n])


@pytest.mark.parametrize("name", sorted(set(STEPS) - {"susceptibility_unwarp"}))
def test_inference_without_a_target_is_served(name, template):
    given = subject(name)
    with_target = make(name, template)(subject(name))
    del given["target"]
    if name == "n4_bias_correction":
        out = make(name, template, field_from=None)(given)
        assert not torch.equal(out["input"].data, sample(name)[0]["input"])
    else:
        out = make(name, template)(given)
        assert torch.equal(out["input"].data, with_target["input"].data)
    assert "target" not in out


def test_one_image_held_under_two_names_is_changed_under_one_only():
    image = ScalarImage(tensor=sample("spatial_smoothing")[0]["input"], affine=route.affine())
    out = make("spatial_smoothing", images=["input"])(Subject(input=image, target=image))
    assert not torch.equal(out["input"].data, out["target"].data)
    assert torch.equal(out["target"].data, sample("spatial_smoothing")[0]["input"])


def test_two_names_of_one_image_change_once_and_together():
    given, twice = subject("spatial_smoothing"), subject("spatial_smoothing")
    twice.add_image(ScalarImage(tensor=twice["input"].data, affine=route.affine()), "image")
    want = make("spatial_smoothing")(given)
    chain = TracedCompose([make("spatial_smoothing", images=["input", "image", "target"])])
    out = chain._plane_call_fresh(twice)
    assert torch.equal(out["input"].data, want["input"].data)
    assert torch.equal(out["image"].data, want["input"].data)
    rows = batch("spatial_smoothing")
    rows["image"] = {**rows["input"]}
    done = make("spatial_smoothing", images=["input"]).apply_device_batch(rows, rows)
    assert done["image"]["data"] is done["input"]["data"]


@pytest.mark.parametrize("held", [torch.as_tensor, np.asarray], ids=["tensor", "numpy"])
def test_a_step_after_registration_reads_the_new_affine_on_the_device_chain(held):
    """``register_to_reference`` moves the input to another grid; the next step must see it. A
    collated affine is a tensor or an array."""
    given = batch("deface", rows=1)
    given["target"]["affine"][:, :3, :3] *= 1.25
    given["target"]["affine"][:, :3, 3] *= 1.25
    for name in ("input", "target"):
        given[name]["affine"] = held(given[name]["affine"])
    moved = RegisterToReference(kind="translation").apply_device_batch(given, given)
    np.testing.assert_allclose(moved["input"]["affine"], given["target"]["affine"])
    out = BrainExtraction(image="target", apply_to=["input"]).apply_device_batch(moved, given)
    assert out["target"] is moved["target"]
    inside = out["brain_mask"]["data"] > 0
    assert float(inside.float().mean()) > 0.05
    assert float(out["input"]["data"][~inside].abs().max()) == 0


@pytest.mark.parametrize("name", ["deface", "slice_timing_correction", "spatial_smoothing"])
def test_a_batch_with_numpy_affines_is_served(name):
    """Every step reads its batch through ``VolumeStep``, so three stand for the nine."""
    given, arrays = batch(name), batch(name)
    for key in ("input", "target"):
        arrays[key]["affine"] = np.asarray(arrays[key]["affine"])
    want, got = (make(name).apply_device_batch(b, b) for b in (given, arrays))
    assert torch.equal(got["input"]["data"], want["input"]["data"])
    np.testing.assert_allclose(got["input"]["affine"], given["input"]["affine"])


KNOWN_WRONG = [
    ("deface", {"apply_to": ["input"]}, "a face left"),
    ("deface", {"angle_deg": 95}, "angle_deg"),
    ("diffusion_motion_correction", {"kind": "quadratic"}, "'affine', 'rigid'"),
    ("diffusion_motion_correction", {"target": "own"}, "'follow', 'keep'"),
    ("diffusion_motion_correction", {"interpolation": "sinc"}, "'linear', 'nearest'"),
    ("deface", {"margin_mm": -1}, "margin_mm must be a number >= 0"),
    ("deface", {"fill": float("nan")}, "fill finite"),
    ("diffusion_motion_correction", {"reference": -1}, "reference must be a whole number >= 0"),
    ("gibbs_unringing", {"axes": [0, 0]}, "in-plane voxel axes"),
    ("gibbs_unringing", {"axes": [0.0, 1.0]}, "axes must be"),
    ("gibbs_unringing", {"images": []}, "names no image"),
    ("gibbs_unringing", {"window": [3, 1]}, "first <= last"),
    ("gibbs_unringing", {"window": [0, 1]}, "window must be"),
    ("gibbs_unringing", {"shifts": 0}, "shifts must be a whole number >= 1"),
    ("gibbs_unringing", {"shifts": 2.5}, "shifts must be a whole number >= 1"),
    ("n4_bias_correction", {"images": "input"}, "list of image names"),
    ("n4_bias_correction", {"images": ["input", "input"]}, "twice"),
    ("n4_bias_correction", {"shrink": 0}, "shrink must be"),
    ("n4_bias_correction", {"mesh": [1, 1]}, "one count per voxel axis"),
    ("n4_bias_correction", {"iterations": []}, "iterations must be"),
    ("n4_bias_correction", {"iterations": [5, -1]}, "iterations must be"),
    ("n4_bias_correction", {"bins": 7}, "bins must be a whole number >= 8"),
    ("n4_bias_correction", {"tolerance": -0.1}, "tolerance must be a number >= 0"),
    ("n4_bias_correction", {"noise": 0}, "noise must be a positive number"),
    ("normalise_to_template", {"template": "/no/such.nii"}, "no template ships"),
    ("normalise_to_template", {"apply_to": ["input"]}, "always moves"),
    ("normalise_to_template", {"mask": "brain_mask"}, "needs template_mask"),
    ("normalise_to_template", {"iterations": []}, "iterations must be"),
    ("normalise_to_template", {"interpolation": "bspline"}, "'linear', 'nearest'"),
    ("normalise_to_template", {"radius": 1.5}, "radius must be a whole number >= 1"),
    ("normalise_to_template", {"smoothing_mm": 0}, "smoothing_mm must be a positive"),
    ("series_motion_correction", {"reference": 0.5}, "reference must be a whole number >= 0"),
    ("series_motion_correction", {"target": "both"}, "'follow', 'own', 'keep'"),
    ("series_motion_correction", {"metric": "ncc"}, "'mutual_information', 'mean_squares'"),
    ("slice_timing_correction", {"times": "dicom"}, "'sidecar', 'header'"),
    ("slice_timing_correction", {"times": [-1.0]}, "times must be a number >= 0"),
    ("slice_timing_correction", {"times": []}, "names no slice"),
    ("slice_timing_correction", {"times": [0.0, 2.0]}, "below the repetition time, 2.0 s by tr_s"),
    ("slice_timing_correction", {"reference_s": 2.5}, "below the repetition time"),
    ("slice_timing_correction", {"reference_s": -1}, "reference_s must be a number >= 0"),
    ("slice_timing_correction", {"slice_axis": None}, "needs slice_axis"),
    ("slice_timing_correction", {"tr_s": 0}, "tr_s must be"),
    ("spatial_smoothing", {"fwhm_mm": 0}, "fwhm_mm must be"),
    ("spatial_smoothing", {"fwhm_mm": True}, "fwhm_mm must be"),
    ("susceptibility_unwarp", {"axis": 3}, "axis must be one of"),
    ("susceptibility_unwarp", {"like_up": ["target"]}, "one phase-encode direction"),
    ("susceptibility_unwarp", {"smooth": -1}, "smooth must be"),
]


@pytest.mark.parametrize(("name", "kwargs", "match"), KNOWN_WRONG)
def test_a_wrong_option_is_refused_when_the_step_is_built(name, kwargs, match, template):
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        make(name, template, **kwargs)


@pytest.mark.parametrize(
    ("name", "kwargs"),
    [
        ("n4_bias_correction", {"tolerance": 0, "iterations": [3, 0]}),
        ("susceptibility_unwarp", {"smooth": 0}),
    ],
)
def test_an_option_the_library_serves_at_zero_is_served(name, kwargs):
    given = subject(name)
    before = given["input"].data.clone()
    assert not torch.equal(make(name, **kwargs)(given)["input"].data, before)


EVERY = sorted([*STEPS, "brain_extraction", "register_to_reference"])


@pytest.mark.parametrize("name", EVERY)
def test_the_options_of_a_step_are_those_the_library_lists(name, template):
    step = make(name, template) if name in STEPS else get_transform(name).cls()
    known = plane_table()["stage"][type(step).__name__]["options"]
    assert sorted(step.args_names) == sorted(known)


@pytest.mark.parametrize("name", EVERY)
def test_an_outline_has_the_shapes_and_grids_of_the_step(name, template):
    step = make(name, template) if name in STEPS else get_transform(name).cls()
    ran, drawn = (
        one(subject(name if name in STEPS else "deface")) for one in (step, step.outlined())
    )
    assert {*ran} == {*drawn}
    for key, image in ran.items():
        if hasattr(image, "affine"):
            assert image.data.shape == drawn[key].data.shape, key
            assert (image.data.dtype, image["type"]) == (drawn[key].data.dtype, drawn[key]["type"])
            np.testing.assert_allclose(image.affine, drawn[key].affine)
        elif torch.is_tensor(image):
            assert image.shape == drawn[key].shape, key


@pytest.mark.parametrize("name", ["brain_extraction", "deface", "normalise_to_template"])
def test_an_outline_refuses_a_grid_the_step_refuses(name, template):
    step = make(name, template) if name in STEPS else get_transform(name).cls()
    given = subject("deface")
    given["input"].affine = np.eye(4)
    with pytest.raises(ValueError, match="identity affine"):
        step.outlined()(given)


WRONG_SAMPLE = [
    ("series_motion_correction", {"reference": 9}, {}, "has 3 volumes"),
    ("diffusion_motion_correction", {"reference": 3}, {}, "has 3 volumes"),
    ("series_motion_correction", {"target": None}, {}, "say in `target`"),
    ("slice_timing_correction", {"tr_s": 3.0}, {"tr": torch.tensor(2.0)}, "disagree"),
    ("slice_timing_correction", {"tr_s": None}, {}, "no repetition time"),
    ("slice_timing_correction", {"times": "sidecar"}, {}, "no source_path"),
    ("susceptibility_unwarp", {"axis": 0}, {}, "contradicts"),
    ("susceptibility_unwarp", {}, {"phase_encode_axis": None}, "declare axis"),
    ("diffusion_motion_correction", {}, {"b_vectors": None}, "no b_values and b_vectors"),
    ("normalise_to_template", {"apply_to": []}, {}, "would stay on the scan's grid"),
    ("normalise_to_template", {}, {"b_vectors": torch.zeros(1, 3)}, "gradient directions"),
    ("n4_bias_correction", {"field_from": "echo2"}, {}, "no image 'echo2'"),
]


@pytest.mark.parametrize(("name", "kwargs", "entries", "match"), WRONG_SAMPLE)
def test_a_sample_the_step_cannot_serve_is_refused(name, kwargs, entries, match, template):
    given = subject(name)
    for key, value in entries.items():
        given[key] = value
    with pytest.raises(ValueError, match=match):
        make(name, template, **kwargs)(given)


@pytest.mark.parametrize(
    "name",
    ["deface", "series_motion_correction", "slice_timing_correction", "susceptibility_unwarp"],
)
def test_images_on_two_grids_are_refused(name):
    given = subject(name)
    at = route.affine()
    at[0, 3] += 5
    given["target"].affine = at
    with pytest.raises(ValueError, match="is not on the grid of"):
        make(name)(given)


def test_a_label_map_is_no_intensity_image_and_goes_to_the_template_by_nearest_voxel(template):
    given = subject("normalise_to_template")
    label = (given["input"].data > 0.4).float() * 3
    given.add_image(LabelMap(tensor=label, affine=route.affine()), "tissue")
    out = make("normalise_to_template", template, apply_to=["target", "tissue"])(given)
    assert set(out["tissue"].data.unique().tolist()) == {0.0, 3.0}
    with pytest.raises(ValueError, match="label map"):
        make("spatial_smoothing", images=["tissue"])(out)
