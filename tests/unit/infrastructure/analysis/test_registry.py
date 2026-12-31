"""The registry of analysis steps, and what every registered step must keep to."""

import ast
import inspect

import pytest

from spectramr.core.native_extension import extension_submodule
from spectramr.infrastructure.analysis import ANALYSIS_STEPS, get_analysis
from spectramr.infrastructure.analysis.registry import AnalysisOptions, register_analysis
from spectramr.infrastructure.analysis.steps._levels import Registering

STEPS = pytest.mark.parametrize("name", sorted(ANALYSIS_STEPS))
#: Options that the step itself acts on: no keyword of the library function.
OWN = {
    ("motion_correct", "radius_mm"), ("register", "interpolation"), ("sequence_safety", "dt_s"),
    ("first_level", "hrf"), ("track_fod", "per_voxel"), ("rf_design", "kind"),
    *((step, "level") for step in ("first_level", "group")),
    *((step, name) for step in ("first_level", "group") for name in ("contrasts", "f_contrasts")),
    *((step, "dimensions") for step in ("wave_harmonic", "highpass", "invert")),
}  # fmt: skip


def _functions(name: str) -> list:
    found = (used.split(".") for used in ANALYSIS_STEPS[name].uses)
    return [getattr(extension_submodule("a test", module), function) for module, function in found]


def test_the_whole_brief_is_registered() -> None:
    assert set(ANALYSIS_STEPS) == {
        "slice_timing", "motion_correct", "smooth", "quality", "first_level", "group", "sign_flip",
        "seed_correlation", "correct_diffusion", "kurtosis", "noddi", "response", "csd", "peaks",
        "track", "track_fod", "wave_harmonic", "highpass", "curl", "invert", "n4", "unring",
        "deface", "estimate_susceptibility", "unwarp", "brain_mask", "register", "to_template",
        "resample", "transfer_labels", "fuse_labels", "region_statistics", "organ_measures",
        "ventricle_function", "wall_thickness", "vessel_flow_measures", "sequence_safety",
        "rf_design",
    }  # fmt: skip


@STEPS
def test_the_ports_are_the_parameters_of_the_step(name) -> None:
    entry = get_analysis(name)
    options, *ports = inspect.signature(entry.run).parameters.values()
    assert options.name == "o" and entry.about
    assert {p.name: p.default is None for p in ports} == {
        p.name: p.optional for p in entry.ports.values()
    }


@STEPS
def test_the_defaults_are_the_library_s(name) -> None:
    """An option repeats the library's default, so a changed one there turns this red."""
    known: dict[str, list] = {}
    for function in _functions(name):
        if callable(function):
            for key, parameter in inspect.signature(function).parameters.items():
                known.setdefault(key, []).append(parameter.default)
    for option, field in ANALYSIS_STEPS[name].options.model_fields.items():
        if (name, option) in OWN or field.is_required():
            continue
        default = field.get_default(call_default_factory=True)
        if default is not None:
            assert option in known, f"{option} reaches no library function"
            assert any(default == d for d in known[option]), (option, default, known[option])


def _reached(entry) -> list[ast.AST]:
    """The functions a step runs, with every function and class of its module they lead to."""
    module = inspect.getmodule(entry.run)
    steps = {e.run.__name__ for e in ANALYSIS_STEPS.values()} - {entry.run.__name__}  # ty: ignore[missing-attribute]
    body = ast.parse(inspect.getsource(module)).body  # ty: ignore[invalid-argument-type]
    defined = {n.name: n for n in body if hasattr(n, "name") and n.name not in steps}
    ahead = [f.__name__ for f in (entry.run, entry.rule, entry.check) if f is not None]
    found = {}
    while ahead:
        name = ahead.pop()
        if name in defined and name not in found:
            found[name] = defined[name]
            ahead += [n.id for n in ast.walk(defined[name]) if isinstance(n, ast.Name)]
    return list(found.values())


@STEPS
def test_the_declared_functions_are_those_it_calls(name) -> None:
    """``uses`` is checked before a run, so a call it leaves out would fail an hour in."""
    entry = ANALYSIS_STEPS[name]
    called = {
        f"{node.value.args[0].value}.{node.attr}"  # ty: ignore[missing-attribute]
        for body in _reached(entry)
        for node in ast.walk(body)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "library"
    }
    if issubclass(entry.options, Registering):
        called.add("spatial.Level")  # by its options
    assert called == set(entry.uses)


def test_the_response_of_the_design_is_the_library_s() -> None:
    from spectramr.infrastructure.analysis.steps.fmri_models import HrfOptions

    paradigm = extension_submodule("a test", "functional_paradigm")
    assert paradigm.HRF(**HrfOptions().kw()) == paradigm.HRF()


def test_options_keep_what_none_means() -> None:
    class Options(AnalysisOptions):
        free: float | None = None
        off: float | None = 128.0

    assert Options().kw() == {"off": 128.0}
    assert Options(off=None, free=1).kw() == {"off": None, "free": 1.0}
    assert Options(free=1).kw("free") == {"off": 128.0}


def test_refusals() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register_analysis("smooth", reads={}, writes={}, uses=())(lambda o: {})
    with pytest.raises(ValueError, match="unknown kind 'picture'"):
        register_analysis("new", reads={"x": "picture"}, writes={}, uses=())(lambda o: {})
    with pytest.raises(ValueError, match=r"unknown analysis step 'smoth'.*'smooth'"):
        get_analysis("smoth")
    assert "new" not in ANALYSIS_STEPS
