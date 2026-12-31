"""The declared spatial steps run before the affines are unified, and refuse k-space."""

import pytest

from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.chain_plan import build_transform_chain
from spectramr.data.chain.registry import get_transform
from spectramr.data.chain.stages import StagePlacement, placement_index
from spectramr.data.plane_spec.spec import build_plane_spec
from spectramr.data.plane_spec.validate import validate_plane_spec
from tests.unit.data.plane_spec._settings import make_settings

NAMES = ("brain_extraction", "register_to_reference")


@pytest.mark.parametrize("name", NAMES)
def test_the_step_runs_after_the_host_readers_and_before_the_affines_are_unified(name):
    at = placement_index(get_transform(name).placement)
    assert placement_index(StagePlacement.METADATA) < at < placement_index(StagePlacement.GEOMETRY)


#: Every option an experiment may write, so a build of spectramr_io that lacks one is seen here.
OPTIONS = {
    "brain_extraction": {
        "image": "target", "apply_to": ["input", "target"], "threshold": 0.4, "smoothness": 2.0,
        "iterations": 500, "height_mm": 160.0,
    },
    "register_to_reference": {
        "reference": "target", "moving": ["input"], "kind": "affine",
        "metric": "mutual_information", "interpolation": "linear",
    },
}  # fmt: skip


def _settings(name, **changed):
    entry = {"name": name, "kwargs": OPTIONS[name]}
    base = {"data__dataset_type": "nifti", "data__processing__transforms": [entry]}
    return make_settings(**{**base, **changed})


@pytest.mark.parametrize("role", ["train", "val"])
@pytest.mark.parametrize("name", NAMES)
def test_both_chains_hold_it_with_every_option_and_before_the_affines_are_unified(name, role):
    chain = build_transform_chain(chain_config_from_settings(_settings(name)), role)
    kinds = [type(t).__name__ for t in chain.transforms]
    cls = get_transform(name).cls.__name__
    step = chain.transforms[kinds.index(cls)]
    assert kinds.index(cls) < kinds.index("EnsureSpatialConsistency")
    for option, value in OPTIONS[name].items():
        got = getattr(step, option)
        assert (list(got) if isinstance(got, tuple) else got) == value, option


@pytest.mark.parametrize("name", NAMES)
def test_the_plan_check_serves_it(name):
    validate_plane_spec(build_plane_spec(_settings(name)))


@pytest.mark.parametrize("name", NAMES)
def test_a_kspace_run_is_refused(name):
    config = chain_config_from_settings(_settings(name, data__dataset_type="kspace"))
    with pytest.raises(ValueError, match="complex_kspace_input"):
        build_transform_chain(config, "train")
