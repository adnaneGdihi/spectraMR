"""``DigitalTwinDegradation`` (the stage over ``degrade/twin_plan.rs``) against the owner's
``apply_transform`` (``data/transforms/tio_physics.py``) with the twin call replaced by the same
native plan: the layout, the ifft2c/fft2c round trip, the unpad/pad of a padded slice, ``input`` and
``target`` are the owner's, to ``FFT_RTOL`` of the image's peak (the stage's FFT is Rust, the
owner's torch). The twin's own stages are tested in spectramr_io's ``tests/test_degrade_twin*.py``.
Refusals are by name."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.core.acquired_extent import extent_stamp
from spectramr.data.plane._native import native
from spectramr.data.plane.draws import draw_scope
from spectramr.data.plane.project.digital_twin_plan import twin_plan
from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider, in_plane_size
from spectramr.infrastructure.physics.digital_twin.regions import checked_region, pad_to, unpad
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

# run_seed=0 draws what an unseeded stage drew.
_Twin = partial(P.DigitalTwinDegradation, run_seed=0)

owner = twin(__name__, "spectramr.data.transforms.tio_physics")

MASTER = 4321
FFT_RTOL = 1e-6
PE, RO, D, COILS = 16, 12, 2, 2  # canonical plane; pe_axis "W"


def make_twin(size=(PE, RO), chain=("b0", "eddy_current", "chemical_shift"), **kw):
    flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
    flags.update({_NATIVE_STAGE_FLAGS[s]: True for s in chain})
    return DigitalTwinSimulator(
        im_size=size, marker_type="none", mask_axis="phase", phase_encode_axis=-2, **flags, **kw
    )


def provider(**kw):
    return TwinProvider(lambda size: make_twin(size, **kw), size=(PE, RO))


class NativeTwin:
    """The owner's twin call with the plan the plane runs, as ``TwinProvider._run`` unpads/pads."""

    acquisition_geometry = None

    def __init__(self, twin):
        self.plan = twin_plan(twin)

    def __call__(self, x, *, degradation_only, coil_sensitivities, seed, acquired=None):
        region = checked_region(acquired, in_plane_size(x))
        padded = region is not None and not region.is_whole_input
        xin = (unpad(x, region) if padded else x).contiguous()
        out = np.empty_like(xin.numpy())
        native.degrade_twin_into(xin.numpy(), out, *self.plan, MASTER)
        y = torch.from_numpy(out)
        return (pad_to(y, region) if padded else y,)


def entries(extent=None):
    """``extent``: the stamp's ``(offset, size)`` in TorchIO order, or ``None`` for no stamp."""
    g = torch.Generator().manual_seed(0)
    e = {"kspace": ("scalar", torch.randn(2 * COILS, PE, RO, D, generator=g)), "file_id": "f0"}
    if extent is not None:
        e["acquired_extent"] = extent_stamp(*extent)
    return e


def both(e, twin):
    want = owner.DigitalTwinDegradation(NativeTwin(twin), pe_axis="W")(build(owner_tio, e))
    stage = _Twin(provider(), pe_axis="W")
    replay = {"DigitalTwinDegradation": {"master_seed": MASTER}}
    got = native.plane_stage_apply(stage, build(T, e), None, replay)
    return want, got


def test_a_whole_slice_is_the_owners_round_trip():
    want, got = both(entries(), make_twin())
    peak = float(want["input"].data.abs().max())
    assert_same(want, got, atol={"input": FFT_RTOL * peak}, history=False)
    assert not torch.equal(got["input"].data, got["target"].data)


def test_a_padded_slice_runs_native_and_is_padded_with_zeros():
    want, got = both(entries(((2, 1, 0), (12, 10, D))), make_twin())
    peak = float(want["input"].data.abs().max())
    assert_same(want, got, atol={"input": FFT_RTOL * peak}, history=False)


def test_one_sample_draws_the_same_every_call_and_samples_differ():
    stage = _Twin(provider(), pe_axis="W")

    def run(file_id):
        e = entries()
        e["file_id"] = file_id
        with T.draw_scope(file_id, pass_index=0, seed=7):
            return native.plane_stage_apply(stage, build(T, e))["input"].data

    assert torch.equal(run("a"), run("a")) and not torch.equal(run("a"), run("b"))


def test_a_draw_outside_a_scope_raises():
    stage = _Twin(provider(), pe_axis="W")
    with pytest.raises(RuntimeError, match="draw_scope"):
        native.plane_stage_apply(stage, build(T, entries()))


@pytest.mark.parametrize(
    "kw, match",
    [({"degradation_only": False}, "degradation_only=False")],
)
def test_unserved_options_raise_by_name(kw, match):
    with pytest.raises(ValueError, match=match):
        _Twin(provider(), pe_axis="W", **kw)


def test_a_crop_or_window_of_an_acquisition_raises():
    stage = _Twin(provider(), pe_axis="W")
    e = entries(((-2, 0, 0), (PE, RO, D)))
    with (
        pytest.raises(ValueError, match="crop or a window"),
        T.draw_scope("s", pass_index=0, seed=1),
    ):
        native.plane_stage_apply(stage, build(T, e))


def test_an_undersampling_twin_on_a_padded_slice_raises():
    stage = _Twin(
        TwinProvider(lambda size: make_twin(size, chain=("undersampling",)), size=(PE, RO)),
        pe_axis="W",
    )
    e = entries(((2, 1, 0), (12, 10, D)))
    with (
        pytest.raises(ValueError, match="undersamples k-space"),
        T.draw_scope("s", pass_index=0, seed=1),
    ):
        native.plane_stage_apply(stage, build(T, e))


def test_a_missing_acquisition_raises_by_name():
    stage = _Twin(provider(), pe_axis="W")
    e = entries()
    del e["kspace"]
    e["input"] = ("scalar", torch.zeros(1, PE, RO, D))
    with (
        pytest.raises(ValueError, match="no acquisition to corrupt"),
        T.draw_scope("s", pass_index=0, seed=1),
    ):
        native.plane_stage_apply(stage, build(T, e))


@pytest.mark.parametrize("chained", [False, True])
def test_motion_is_read_at_the_stamped_voxel_size(chained, caplog):
    def run(spacing, **kw):
        twin_ = provider(chain=("motion",), arm_name=f"arm_{spacing}_{chained}", **kw)
        stage = _Twin(twin_, pe_axis="W")
        e = entries()
        if spacing is not None:
            e["voxel_spacing_mm"] = torch.tensor([spacing, spacing])
        with draw_scope("f0", seed=7):  # one seed: the runs differ only in the voxel size
            out = (T.Compose([stage]) if chained else stage)(build(T, e))
        return out["input"].data, stage.plan_levels["motion_voxel_mm"]

    stamped, shared = run(0.25)
    declared, built = run(None, voxel_spacing_source="declared", voxel_spacing_mm=(0.25, 0.25))
    unstamped, _ = run(None)
    assert built == 0.25  # in the plan at construction, so it needs no override
    torch.testing.assert_close(stamped, declared)
    assert not torch.allclose(stamped, unstamped)
    assert shared == 1.0  # the shared stage is not mutated
    assert f"arm_0.25_{chained}" not in caplog.text and f"arm_None_{chained}" in caplog.text
