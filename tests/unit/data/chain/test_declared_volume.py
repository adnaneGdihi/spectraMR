"""The declared volume and series steps: where they run, what the signature holds, what a config
may not ask."""

import pytest

from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.chain.declared_resize import DECLARED_CHECKS
from spectramr.data.chain.declared_volume import VOLUME_CHECKS
from spectramr.data.chain.registry import get_transform
from spectramr.data.chain.signature import compute_infer_signature, compute_transform_signature
from spectramr.data.plane_spec.spec import build_plane_spec
from spectramr.data.plane_spec.validate import validate_plane_spec
from tests.unit.data.plane.project import _series_route as route
from tests.unit.data.plane_spec._settings import make_settings
from tests.utils import nifti_fixture as nii

#: Every option an experiment may write, with one other value of one option.
OPTIONS = {
    "canonical_orientation": ({}, {}),
    "deface": ({
        "image": "target", "apply_to": ["input", "target"], "mask": "brain_mask", "margin_mm": 4.0,
        "angle_deg": 15.0, "fill": 0.5,
    }, {"margin_mm": 9.0}),
    "diffusion_motion_correction": ({
        "image": "input", "target": "keep", "kind": "rigid", "reference": 1,
        "interpolation": "bspline",
    }, {"kind": "affine"}),
    "gibbs_unringing": ({
        "images": ["input", "target"], "axes": [1, 2], "shifts": 10, "window": [1, 2],
    }, {"shifts": 12}),
    "n4_bias_correction": ({
        "images": ["input", "target"], "field_from": "target", "mask": None, "shrink": 2,
        "mesh": [2, 1, 1], "iterations": [20, 10], "tolerance": 0.01, "fwhm": 0.2, "noise": 0.02,
        "bins": 100,
    }, {"images": ["input"]}),
    "normalise_to_template": ({
        "template": "{t}", "image": "target", "apply_to": ["input"], "template_mask": "{t}",
        "mask": "brain_mask", "interpolation": "nearest", "iterations": [5, 0],
        "smoothing_mm": 3.0, "radius": 3,
    }, {"radius": 2}),
    "series_motion_correction": ({
        "image": "input", "target": "own", "reference": 0, "metric": "mean_squares",
        "interpolation": "linear",
    }, {"target": "keep"}),
    "slice_timing_correction": ({
        "times": [0.0, 1.0], "image": "input", "target": "follow", "slice_axis": 1, "tr_s": 2.0,
        "reference_s": 0.5,
    }, {"times": [1.0, 0.0]}),
    "spatial_smoothing": ({"fwhm_mm": 6.0, "images": ["target"], "mask": "brain_mask"},
                          {"fwhm_mm": 8.0}),
    "susceptibility_unwarp": ({
        "up": "target", "down": "input", "axis": 1, "like_up": ["echo1"], "like_down": ["echo2"],
        "smooth": 0.05,
    }, {"smooth": 0.1}),
}  # fmt: skip
NAMES = sorted(OPTIONS)
TURN = {"name": "canonical_orientation"}
TABLE = {
    "enabled": True, "source": "yaml_inline", "fields": ["b_value", "bvec"], "strict": False,
}  # fmt: skip


@pytest.fixture(scope="module")
def template(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("template") / "t1.nii"
    nii.save(nii.Nifti1Image(route.small_head(), route.affine()), str(path))
    return str(path)


def _settings(steps, **changed):
    base = {
        "data__dataset_type": "nifti", "data__acquisition_metadata": TABLE,
        "data__processing__transforms": steps,
    }  # fmt: skip
    return make_settings(**{**base, **changed})


def _step(name, template, **changed) -> dict:
    kwargs = {k: template if v == "{t}" else v for k, v in {**OPTIONS[name][0], **changed}.items()}
    return {"name": name, "kwargs": kwargs}


def _chain(config, role="train"):
    return build_transform_chain(chain_config_from_settings(config), role)


def test_every_check_is_mounted_and_every_step_is_listed():
    assert set(VOLUME_CHECKS) == set(NAMES)
    assert all(DECLARED_CHECKS[n] is VOLUME_CHECKS[n] for n in NAMES)


@pytest.mark.parametrize("role", ["train", "val"])
@pytest.mark.parametrize("name", NAMES)
def test_both_chains_hold_it_with_every_option_before_the_affines_are_unified(name, role, template):
    declared = _step(name, template)
    chain = _chain(_settings([declared]), role)
    kinds = [type(t).__name__ for t in chain.transforms]
    at = kinds.index(get_transform(name).cls.__name__)
    assert kinds.index("LoadDWIMetadata") < at < kinds.index("EnsureSpatialConsistency")
    step = chain.transforms[at]
    assert sorted(step.args_names) == sorted(declared["kwargs"])
    for option, value in declared["kwargs"].items():
        got = getattr(step, option)
        assert (list(got) if isinstance(got, tuple) else got) == value, option


def _train_signature(config):
    return compute_transform_signature(_chain(config, "train"))


@pytest.mark.parametrize("compute", [_train_signature, compute_infer_signature])
@pytest.mark.parametrize("name", sorted(n for n, (_, other) in OPTIONS.items() if other))
def test_an_option_changes_the_signature_of_training_and_inference(name, compute, template):
    def of(**changed):
        return compute(_settings([_step(name, template, **changed)]))

    assert of() == of() != of(**OPTIONS[name][1])


@pytest.mark.parametrize("compute", [_train_signature, compute_infer_signature])
def test_the_turn_changes_the_signature(compute):
    assert compute(_settings([TURN])) != compute(_settings([]))


@pytest.mark.parametrize(
    ("steps", "changed", "reason"),
    [
        ([TURN, TURN], {}, "declared_twice"),
        ([{"name": "gibbs_unringing", "kwargs": {}}, TURN], {}, "declared_too_late"),
        ([TURN], {"data__dataset_type": "quantitative"}, "no_file_affine"),
    ],
)
def test_a_turn_that_would_come_late_or_have_no_affine_is_refused(steps, changed, reason):
    with pytest.raises(ValueError, match=reason):
        _chain(_settings(steps, **changed))


def test_the_signature_holds_the_template_and_not_where_it_lies(template, tmp_path):
    def of(volume):
        path = tmp_path / f"{len(list(tmp_path.iterdir()))}.nii"
        nii.save(nii.Nifti1Image(volume, route.affine()), str(path))
        step = {"name": "normalise_to_template", "kwargs": {"template": str(path)}}
        return compute_infer_signature(_settings([step]))

    head = route.small_head()
    assert of(head) == of(head) != of(1.1 * head)


@pytest.mark.parametrize("name", NAMES)
def test_the_plan_check_serves_it(name, template):
    validate_plane_spec(build_plane_spec(_settings([_step(name, template)])))


@pytest.mark.parametrize("name", NAMES)
def test_a_kspace_run_is_refused(name, template):
    with pytest.raises(ValueError, match="complex_kspace_input"):
        _chain(_settings([_step(name, template)], data__dataset_type="kspace"))


@pytest.mark.parametrize("name", NAMES)
def test_an_unknown_option_is_refused(name, template):
    with pytest.raises((TypeError, ValueError), match="strength"):
        _chain(_settings([_step(name, template, strength=1)]))


SMOOTH = {"name": "spatial_smoothing", "kwargs": {"fwhm_mm": 6.0}}
RING = {"name": "gibbs_unringing", "kwargs": {}}
PAIR = {"name": "susceptibility_unwarp", "kwargs": {"axis": 1}}
REGISTER = {"name": "register_to_reference", "kwargs": {}}
TIMES = {"name": "slice_timing_correction", "kwargs": {"times": "header"}}


@pytest.mark.parametrize("steps", [[SMOOTH, RING], [REGISTER, PAIR], [REGISTER, TIMES]])
def test_a_step_that_needs_the_acquired_grid_may_not_come_late(steps):
    with pytest.raises(ValueError, match="declared_too_late"):
        _chain(_settings(steps))
    _chain(_settings(steps[::-1]))


@pytest.mark.parametrize("name", ["series_motion_correction", "slice_timing_correction"])
def test_a_functional_run_says_what_happens_to_its_target(name, template):
    fmri = {"data__dataset_type": "fmri", "data__fmri": {"enabled": True, "tr_seconds": 2.0}}
    with pytest.raises(ValueError, match="target_undeclared"):
        _chain(_settings([_step(name, template, target=None)], **fmri))
    _chain(_settings([_step(name, template)], **fmri))


@pytest.mark.parametrize(
    ("changed", "match"),
    [
        ({"tr_s": None, "times": [0.0, 1.5]}, "data.fmri.tr_seconds"),
        ({"tr_s": None, "reference_s": 1.2}, "data.fmri.tr_seconds"),
        ({"tr_s": 2.0}, "contradicts data.fmri.tr_seconds"),
    ],
)
def test_slice_times_lie_within_the_repetition_of_the_run(changed, match, template):
    fmri = {"data__dataset_type": "fmri", "data__fmri": {"enabled": True, "tr_seconds": 1.2}}
    with pytest.raises(ValueError, match=match):
        _chain(_settings([_step("slice_timing_correction", template, **changed)], **fmri))


def test_the_signatures_are_those_of_the_steps_as_first_wired(template):
    """A checkpoint holds the hash, so its options may move but not change."""
    want = {
        "brain_extraction": "b8f9220c811322bcb6063770264422f99b551b4510be7492e8eaf60a59e10e98",
        "n4_bias_correction": "23d95d2529707620ce9267eafc736ef111e41c3ce3eef751881eaa992c09c4e5",
    }
    kwargs = {
        "brain_extraction": {"apply_to": ["target"], "threshold": 0.4, "height_mm": None},
        "n4_bias_correction": OPTIONS["n4_bias_correction"][0],
    }
    for name, signature in want.items():
        step = {"name": name, "kwargs": kwargs[name]}
        assert compute_infer_signature(_settings([step])) == signature, name


def test_directions_must_be_read_for_a_diffusion_run(template):
    step = _step("diffusion_motion_correction", template)
    for fields in ([], ["b_value"]):
        with pytest.raises(ValueError, match="no_gradient_table"):
            _chain(_settings([step], data__acquisition_metadata={**TABLE, "fields": fields}))
