"""The cine augmentations against the recorded owner tape: bitwise in every plane dtype
given the owner's draws (read back from its stamps), stamps, label maps and
absent keys skipped, native draws by range, refusals."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, history, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.temporal_aug")

DTYPES = [torch.float32, torch.float64, torch.complex64, torch.int16, torch.float16]


def _entries(dtype=torch.float32, frames=6):
    g = torch.Generator().manual_seed(0)
    x = (torch.randn(frames, 4, 3, 2, generator=g) * 9).to(dtype)
    return {
        "input": ("scalar", x),
        "target": ("scalar", x + 1 if dtype != torch.complex64 else x),
        "mask": ("label", torch.ones(1, 4, 3, 2)),
        "n": 2,
    }


def _replay(cls, want, kw) -> dict:
    """The owner's draws read back from its stamps (torchio's ``__call__`` draws first), replayed
    only where the stage draws (a zero shift range or dropout rate draws nothing)."""
    if cls == "PhaseShiftTransform":
        role = {"shift": want.get("phase_shift_applied", 0)} if kw.get("max_shift", 4) else {}
    elif cls == "TemporalFlipTransform":
        role = {"u": 0.0 if want.get("temporal_flip_applied") else 1.0}
    elif kw.get("dropout_rate", 0.1):
        role = {"keep": torch.tensor(want.get("frame_dropout_mask", []), dtype=torch.bool)}
    else:
        role = {}
    return {cls: role} if role else {}


def _run(cls, entries, seed=0, **kw):
    torch.manual_seed(seed)
    want = getattr(owner, cls)(**kw)(build(owner_tio, entries))
    port, subject = getattr(P, cls)(**kw), build(T, entries)
    got = native.plane_stage_apply(port, subject, None, _replay(cls, want, kw))
    assert_same(want, got, history=False)


CASES = [
    ("PhaseShiftTransform", {"max_shift": 2}),
    (
        "PhaseShiftTransform",
        {"max_shift": 1, "include_zero": False, "image_keys": ("target", "mask")},
    ),
    ("PhaseShiftTransform", {"max_shift": 0}),
    ("TemporalFlipTransform", {"p": 0.9}),
    ("TemporalFlipTransform", {"p": 0.0, "image_keys": ("input", "absent")}),
    ("FrameDropoutTransform", {"dropout_rate": 0.5}),
    ("FrameDropoutTransform", {"dropout_rate": 1.0, "only_input": False}),
    ("FrameDropoutTransform", {"dropout_rate": 0.0}),
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("cls, kw", CASES)
@pytest.mark.parametrize("seed", [0, 5])
def test_bitwise_the_owners_given_its_draws(cls, kw, dtype, seed):
    _run(cls, _entries(dtype), seed=seed, **kw)


def test_a_frame_count_mismatch_raises_as_the_owner():
    e = _entries()
    e["target"] = ("scalar", torch.zeros(3, 4, 3, 2))
    with pytest.raises(IndexError):
        _run("FrameDropoutTransform", e, dropout_rate=0.5, only_input=False)


def test_native_draws_stay_in_range():
    for k in range(20):
        with T.draw_scope(f"s{k}", pass_index=0, seed=3):
            out = P.PhaseShiftTransform(max_shift=2, include_zero=False)(build(T, _entries()))
            assert out["phase_shift_applied"] in (-2, -1, 1, 2)
            out = P.FrameDropoutTransform(dropout_rate=0.99)(build(T, _entries()))
            assert any(out["frame_dropout_mask"])


@pytest.mark.parametrize("cls, kw", [("PhaseShiftTransform", {"max_shift": -1}),
                                     ("TemporalFlipTransform", {"p": 2.0}),
                                     ("FrameDropoutTransform", {"dropout_rate": -0.1})])  # fmt: skip
def test_construction_errors_are_the_owners(cls, kw):
    with pytest.raises(ValueError) as want:
        getattr(owner, cls)(**kw)
    with pytest.raises(ValueError) as got:
        getattr(P, cls)(**kw)
    assert str(got.value) == str(want.value)


def test_the_stage_refuses_a_negative_max_shift_as_the_owner():
    """The stage refuses it itself: a plan built from options never runs the shell's check."""
    with pytest.raises(ValueError) as want:
        owner.PhaseShiftTransform(max_shift=-1)
    port = P.PhaseShiftTransform(max_shift=2)
    port.max_shift = -1
    with T.draw_scope("s", pass_index=0, seed=0), pytest.raises(ValueError) as got:
        native.plane_stage_apply(port, build(T, _entries()), None, {})
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("cls, kw", CASES)
def test_history_is_the_owners(cls, kw):
    torch.manual_seed(0)
    want = getattr(owner, cls)(**kw)(build(owner_tio, _entries()))
    with T.draw_scope("s", pass_index=0, seed=0):
        got = getattr(P, cls)(**kw)(build(T, _entries()))
    assert history(want) == history(got)
