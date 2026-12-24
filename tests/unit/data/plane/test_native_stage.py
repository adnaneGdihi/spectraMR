"""``NativeStage``: the one owner of a shell's native ``apply_transform`` and its copy-on-write mark."""

from __future__ import annotations

import copy
import importlib
import inspect
import pkgutil

import pytest

import spectramr.data.plane as plane_pkg
from spectramr.data.plane._native import native
from spectramr.data.plane.artifacts import Spike
from spectramr.data.plane.intensity import Gamma
from spectramr.data.plane.project.intensity_augmentation import RandomBrightness
from spectramr.data.plane.transform import NativeStage, Transform


def _shells() -> set[type]:
    mods = [
        importlib.import_module(m.name)
        for m in pkgutil.walk_packages(plane_pkg.__path__, plane_pkg.__name__ + ".")
    ]
    return {
        c
        for m in mods
        for _, c in inspect.getmembers(m, inspect.isclass)
        if issubclass(c, NativeStage) and c is not NativeStage
    }


def test_every_shell_resolves_the_one_native_apply():
    shells = _shells()
    assert shells
    for c in shells:
        assert c.apply_transform is NativeStage.apply_transform, c
        assert c._plane_native_apply is c.apply_transform, c
        assert "_plane_stage" in c.__dict__, c


def test_a_shell_deep_copies_and_inverts():
    # A plain mixin ahead of the pyo3 base made deepcopy call TransformCore.__new__ unsafely.
    t = Spike({"input": [[0.1, 0.2, 0.3]]}, {"input": 1.0})
    assert copy.deepcopy(t).spikes_positions == t.spikes_positions
    assert t.inverse().invert_transform is True


def test_overriding_apply_transform_drops_the_copy_on_write_mark():
    class Custom(Spike):
        def apply_transform(self, subject):
            return subject

    assert Custom.apply_transform is not Custom._plane_native_apply
    assert issubclass(Custom, Transform)


def test_an_option_with_no_plane_form_is_refused_by_name():
    with pytest.raises(TypeError, match="option gamma"):
        native.plane_stage_apply(Gamma({"input": object()}), None)


def test_the_generic_options_are_the_build_spec_read_by_attribute():
    t = RandomBrightness((0.9, 1.1), include=["input"])
    assert "_plane_options" not in type(t).__dict__
    names = [n for n, _ in native.plane_stage_spec("RandomBrightness")]
    assert list(t._plane_options()) == names
    assert t._plane_options() == {
        "brightness_range": (0.9, 1.1),
        "include": ["input"],
        "exclude": None,
    }


def test_a_shell_missing_a_spec_attribute_raises_by_name():
    class Bare(NativeStage, Transform):
        _plane_stage = "RandomBrightness"

    with pytest.raises(AttributeError, match="brightness_range"):
        Bare()._plane_options()


def test_a_stage_name_the_table_does_not_serve_is_a_key_error():
    with pytest.raises(KeyError, match="NoSuchStage"):
        native.plane_stage_spec("NoSuchStage")
