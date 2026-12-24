"""``plane_stage_apply(..., replay=...)`` on real stages: each refusal of the replay store by name
(unknown op, unknown role, wrong type, a value the call never consumes), the retired ``overrides``
spelling of a draw refused as an unknown option, and tensors replayed without rounding."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane.project._parity import build, kspace_entries
from tests.unit.data.plane.project._parity import plane as T


def _cine():
    return {"input": ("scalar", torch.arange(6 * 4 * 3 * 2, dtype=torch.float32).reshape(6, 4, 3, 2))}


def _dropout(replay=None, overrides=None):
    port = P.CoilDropout(probability=0.5, min_coils=2)
    return native.plane_stage_apply(port, build(T, kspace_entries()), overrides, replay)


def test_an_unknown_op_is_refused_by_name():
    with pytest.raises(ValueError, match=r'"Nope" is not an operation that replays draws'):
        _dropout({"Nope": {"keep": [True]}})


def test_an_unknown_role_is_refused_by_name():
    with pytest.raises(ValueError, match=r"\"probability\" is not a replayable draw of CoilDropout"):
        _dropout({"CoilDropout": {"probability": 0.5}})


def test_a_value_of_the_wrong_type_is_refused_by_name():
    with pytest.raises(ValueError, match=r"injected draw CoilDropout.keep is not a list of a bool"):
        _dropout({"CoilDropout": {"keep": "all"}})


def test_a_value_the_call_never_draws_is_refused_at_its_end():
    port = P.PhaseShiftTransform(max_shift=0)
    with pytest.raises(ValueError, match=r"PhaseShiftTransform.shift not consumed by the call"):
        native.plane_stage_apply(port, build(T, _cine()), None, {"PhaseShiftTransform": {"shift": 1}})


def test_the_retired_overrides_spelling_of_a_draw_is_an_unknown_option():
    with pytest.raises(ValueError, match=r'CoilDropout has no option "keep"'):
        _dropout(overrides={"keep": [True, True, True, True]})


def test_a_replayed_tensor_is_read_without_rounding():
    keep = torch.tensor([True, False, True, True])
    got = _dropout({"CoilDropout": {"keep": keep}})
    assert torch.equal(got["coil_keep"], keep)
    port = P.TemporalFlipTransform(p=0.5)
    u = torch.tensor(0.5 - 2.0**-40, dtype=torch.float64)
    out = native.plane_stage_apply(port, build(T, _cine()), None, {"TemporalFlipTransform": {"u": u}})
    assert bool(out["temporal_flip_applied"])
