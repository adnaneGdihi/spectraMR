"""The replacement must match the frozen torchio 1.2.1 API: names, signatures, required members.

The manifest is a frozen record; torchio is not a dependency.
"""

import importlib
import inspect
import json
import types
from pathlib import Path

import pytest

from tests.contracts.torchio_api import conftest as cfg

MANIFEST = json.loads(Path(__file__).with_name("torchio_api_manifest.json").read_text())

# Members src/spectramr/data calls on torchio objects (grep: get_images*, add_image, remove_image,
# update_attributes, check_consistent_spatial_shape, .tensor, .affine, set_data, spatial_shape).
_IMAGE = ("data", "tensor", "affine", "spacing", "spatial_shape", "shape", "set_data")
REQUIRED_MEMBERS = {
    "Subject": (
        "add_image",
        "remove_image",
        "get_images",
        "get_images_names",
        "get_images_dict",
        "update_attributes",
        "check_consistent_spatial_shape",
        "spatial_shape",
        "spacing",
        "shape",
    ),
    "Image": _IMAGE,
    "ScalarImage": _IMAGE,
    "LabelMap": _IMAGE,
}


def default_repr(default) -> str:
    """Callable defaults are compared as a kind, not by function name or address."""
    return "<callable>" if callable(default) and not isinstance(default, type) else repr(default)


def _signature(obj) -> list[tuple[str, str, str]]:
    return [
        (p.name, p.kind.name, "<required>" if p.default is p.empty else default_repr(p.default))
        for p in inspect.signature(obj).parameters.values()
    ]


def check_conformance(module, manifest, phase, current_phase, required) -> list[str]:
    """Return every way ``module`` departs from the manifest; an empty list is conformant."""
    problems = []
    exported = list(getattr(module, "__all__", ()))
    for name in exported:
        if name not in phase:
            problems.append(f"unknown name in __all__: {name}")
    for name, delivered in phase.items():
        if delivered <= current_phase and name not in exported:
            problems.append(f"missing current-phase name: {name}")
    for name in exported:
        if phase.get(name, current_phase + 1) > current_phase or not hasattr(module, name):
            continue
        spec, obj = manifest["names"][name], getattr(module, name)
        if spec["kind"] == "class":
            expected = [(p["name"], p["kind"], p["default"]) for p in spec["parameters"]]
            if _signature(obj) != expected:
                problems.append(f"{name}: signature {_signature(obj)} != {expected}")
            for member in required.get(name, ()):
                if not hasattr(obj, member):
                    problems.append(f"{name}: missing member {member}")
        elif spec["kind"] == "constant" and repr(obj) != spec["value"]:
            problems.append(f"{name}: value {obj!r} != {spec['value']}")
    return problems


def test_required_members_are_in_the_manifest():
    for name, members in REQUIRED_MEMBERS.items():
        assert set(members) <= set(MANIFEST["names"][name]["members"]), name


def test_plane_conforms_to_the_manifest():
    module = importlib.import_module(cfg.PLANE)
    problems = check_conformance(module, MANIFEST, cfg.PHASE, cfg.CURRENT_PHASE, REQUIRED_MEMBERS)
    assert not problems, "\n".join(problems)


# Planted violations: fake modules the same checker must reject.


def _fake(**names):
    module = types.ModuleType("fake")
    for key, value in names.items():
        setattr(module, key, value)
    module.__all__ = list(names)
    return module


def _make_class(name, parameters, members=()):
    src = f"def __init__(self, {parameters}): pass" if parameters else "def __init__(self): pass"
    scope: dict = {}
    exec(src, scope)
    return type(name, (), {"__init__": scope["__init__"], **dict.fromkeys(members, lambda s: None)})


_MANIFEST = {
    "names": {
        "Image": {
            "kind": "class",
            "parameters": [
                {"name": "path", "kind": "POSITIONAL_OR_KEYWORD", "default": "None"},
                {"name": "type", "kind": "POSITIONAL_OR_KEYWORD", "default": "None"},
            ],
        }
    }
}
_PHASE = {"Image": 1, "Later": 2}
_REQ = {"Image": ("data",)}


def _check(module):
    return check_conformance(module, _MANIFEST, _PHASE, 1, _REQ)


def _good():
    return _make_class("Image", "path=None, type=None", ("data",))


def test_planted_good_module_is_clean():
    assert _check(_fake(Image=_good())) == []


@pytest.mark.parametrize(
    ("klass", "needle"),
    [
        (_make_class("Image", "file=None, type=None", ("data",)), "signature"),
        (_make_class("Image", "type=None, path=None", ("data",)), "signature"),
        (_make_class("Image", "path=0, type=None", ("data",)), "signature"),
        (_make_class("Image", "path=None, type=None"), "missing member data"),
    ],
    ids=["renamed", "reordered", "changed-default", "missing-member"],
)
def test_planted_signature_and_member_violations_are_caught(klass, needle):
    assert any(needle in p for p in _check(_fake(Image=klass)))


def test_planted_unknown_name_is_caught():
    problems = _check(_fake(Image=_good(), Extra=_good()))
    assert "unknown name in __all__: Extra" in problems


def test_planted_missing_current_phase_name_is_caught():
    assert "missing current-phase name: Image" in _check(_fake())


def test_later_phase_name_may_be_absent():
    assert _check(_fake(Image=_good())) == []
