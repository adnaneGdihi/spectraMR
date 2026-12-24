"""``MetaTaskUndersample`` (``transforms::project::meta_task``): the keys it writes, the option and
source refusals by name. The tensors it writes are compared with the owner's in
``tests/unit/data/plane/test_meta_task.py``."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane.project._parity import build
from tests.unit.data.plane.project._parity import plane as T


def _entries(key="target", shape=(1, 16, 12, 1)):
    g = torch.Generator().manual_seed(0)
    return {key: ("scalar", torch.rand(*shape, generator=g))}


def test_the_stage_writes_the_masked_input_and_a_copy_of_the_target():
    out = P.MetaTaskUndersample(acceleration=8.0)(build(T, _entries()))
    assert list(out.keys()) == ["target", "task_input", "task_target"]
    assert torch.equal(out["task_target"].data, out["target"].data)
    assert out["task_input"].data.shape == out["target"].data.shape
    assert not torch.allclose(out["task_input"].data, out["target"].data, atol=1e-3)


def test_without_an_acceleration_the_input_is_a_copy():
    out = P.MetaTaskUndersample()(build(T, _entries("hr")))
    assert torch.equal(out["task_input"].data, out["hr"].data)


def test_a_subject_with_no_source_is_refused_by_name():
    with pytest.raises(KeyError, match=r"none of \['hr', 'target', 'kspace'\]"):
        P.MetaTaskUndersample(acceleration=4.0)(build(T, _entries("input")))


def test_a_subject_that_already_holds_an_output_is_refused():
    once = P.MetaTaskUndersample(acceleration=4.0)(build(T, _entries()))
    with pytest.raises(KeyError, match="already holds 'task_input'"):
        P.MetaTaskUndersample(acceleration=4.0)(once)


def test_a_complex_image_is_refused_by_dtype():
    z = torch.complex(torch.rand(1, 8, 8, 1), torch.rand(1, 8, 8, 1))
    with pytest.raises(TypeError, match="float32 or float64 image"):
        P.MetaTaskUndersample(acceleration=4.0)(build(T, {"target": ("scalar", z)}))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "4", [4.0]])
def test_a_bad_acceleration_is_refused(bad):
    with pytest.raises(ValueError, match="must be a finite number or None"):
        P.MetaTaskUndersample(acceleration=bad)


@pytest.mark.parametrize("override", ["acceleration", "draws"])
def test_every_override_is_refused_by_name(override):
    t = P.MetaTaskUndersample(acceleration=4.0)
    want = f'MetaTaskUndersample has no option "{override}"; its options are []'
    with pytest.raises(ValueError) as e:
        native.plane_stage_apply(t, build(T, _entries()), {override: 2.0})
    assert str(e.value) == want


def test_a_misspelt_option_is_refused_by_name():
    native.plane_project_check("MetaTaskUndersample", {"acceleration": 4.0})
    with pytest.raises(ValueError, match='has no option "acelleration"'):
        native.plane_project_check("MetaTaskUndersample", {"acelleration": 4.0})
