"""Rust's stage listing names every plane transform class, by how the tree builder hosts it."""

import inspect

import pytest

pytest.importorskip("spectramr_io")

import spectramr.data.plane as plane
import spectramr.data.plane.project as project
from spectramr.data.plane.transform import (
    IntensityTransform,
    RandomTransform,
    SpatialTransform,
    Transform,
)
from spectramr.data.plane_spec.errors import PlaneRefused
from spectramr.data.plane_spec.spec import build_plane_spec
from spectramr.data.plane_spec.validate import plane_table, validate_plane_spec
from tests.unit.data.plane_spec._settings import make_settings

_BASES = {Transform, IntensityTransform, RandomTransform, SpatialTransform}


def _classes() -> dict[str, type]:
    found = {}
    for module in (plane, project):
        for name in dir(module):
            obj = getattr(module, name)
            if isinstance(obj, type) and issubclass(obj, Transform) and obj not in _BASES:
                found[obj.__name__] = obj
    return found


def test_every_plane_class_is_a_listed_stage_tree_or_python_step():
    rows = plane_table()["stage"]
    for name, cls in _classes().items():
        assert name in rows, name
        declared = cls.__dict__.get("_plane_stage")
        if declared is not None:
            assert declared == name and rows[name]["status"] == "served", name


def test_the_python_steps_are_the_classes_with_no_stage():
    rows = plane_table()["stage"]
    steps = {k for k, row in rows.items() if row["status"] == "python_step"}
    classes = _classes()
    assert steps <= set(classes)
    for name in steps:
        assert classes[name].__dict__.get("_plane_stage") is None, name


#: Stages whose listed options are exactly their shell's named constructor parameters; a torchio
#: base argument a shell takes through ``**kwargs`` stays refused.
SHELL_LISTED = (
    "ComplementaryRepMasking",
    "ESPIRiTSensitivityTransform",
    "SyntheticMarkerTransform",
    "SyntheticLesionTransform",
    "MRFSpiralTrajectorySimulation",
    "SliceProfileTransform",
    "ScoutAcquisitionTransform",
)


@pytest.mark.parametrize("name", SHELL_LISTED)
def test_a_listed_stage_serves_exactly_its_shells_named_options(name):
    params = inspect.signature(_classes()[name].__init__).parameters.values()
    named = [p.name for p in params if p.name != "self" and p.kind is not p.VAR_KEYWORD]
    assert plane_table()["stage"][name]["options"] == named


def test_the_ulf_render_serves_its_operator_options_not_the_torchio_base_ones():
    named = [
        p.name
        for p in inspect.signature(_classes()["SimulateULFFromQMaps"].__init__).parameters.values()
        if p.name not in ("self", "include", "exclude", "copy") and p.kind is not p.VAR_KEYWORD
    ]
    assert plane_table()["stage"]["SimulateULFFromQMaps"]["options"] == named


@pytest.mark.parametrize("name", (*SHELL_LISTED, "SimulateULFFromQMaps"))
@pytest.mark.parametrize("extra", ["p", "include"])
def test_an_unlisted_option_is_refused_by_name_at_spec_time(name, extra):
    spec = build_plane_spec(make_settings())
    fields = {n: getattr(spec, n) for n in spec.__dataclass_fields__}
    first = spec.chain["train"]["stages"][0]
    served = dict.fromkeys(plane_table()["stage"][name]["options"])
    for options, refused in ((served, None), ({**served, extra: 0.5}, extra)):
        stage = {**first, "kind": name, "options": options, "stages": ()}
        chain = {role: {**plan, "stages": (stage,)} for role, plan in spec.chain.items()}
        planned = type(spec)(**{**fields, "chain": chain})
        if refused is None:
            validate_plane_spec(planned)
            continue
        with pytest.raises(PlaneRefused) as err:
            validate_plane_spec(planned)
        assert (err.value.kind, err.value.option) == (name, refused)
