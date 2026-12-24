"""``Ghosting`` and ``Spike`` (and their random forms) against the frozen ``data/volumes`` tapes."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.data.plane._native import native
from tests.unit.data.plane._cases import matches_golden, plane, subject
from tests.unit.data.plane._draws import (
    over_samples,
    replay_oracle,
    same_history,
    scoped,
    unchanged,
)
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane._parity_bindings import parity_only

volumes = twin(__name__, "spectramr.data.volumes")

# rustfft against torch's pocketfft, both in complex64 for float32 data: the round trip agrees
# to a few float32 ulps of the data's range (measured 9.5e-7 on [0, 1) data).
FFT_ATOL32 = 4e-6
FFT_RTOL64 = 1e-12


def _close(got, want, dtype):
    if dtype == torch.float64:
        torch.testing.assert_close(got, want, rtol=0, atol=FFT_RTOL64 * float(want.abs().max()))
    else:
        torch.testing.assert_close(got, want, rtol=0, atol=FFT_ATOL32 * float(want.abs().max()))


GHOSTING = {
    "axis0": {"num_ghosts": 4, "axis": 0, "intensity": 0.7, "restore": None},
    "axis1-restore": {"num_ghosts": 3, "axis": 1, "intensity": 0.9, "restore": 0.2},
    "axis2-odd": {"num_ghosts": 5, "axis": 2, "intensity": 1.3, "restore": 0.05},
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int16])
@pytest.mark.parametrize("name", sorted(GHOSTING))
def test_ghosting_matches_the_owner(name, dtype):
    x = (torch.rand(2, 15, 12, 9, generator=torch.Generator().manual_seed(2)) * 100).to(dtype)

    def run(t):
        twin = t.transforms.Ghosting if t is plane else volumes.ghosting.Ghosting
        return twin(**GHOSTING[name])(t.Subject(image=t.ScalarImage(tensor=x)))["image"].data

    got, want = run(plane), run(volumes)
    assert got.dtype == want.dtype
    _close(got, want, dtype)


SPIKES = {
    "one": ([[0.3, 0.6, 0.1]], 1.5),
    "three": ([[0.1, 0.2, 0.3], [0.9, 0.5, 0.0], [0.5, 0.5, 0.5]], 2.0),
    "negative": ([[0.7, 0.1, 0.4]], -0.8),
}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("name", sorted(SPIKES))
def test_spike_matches_the_owner(name, dtype):
    x = (torch.rand(2, 14, 11, 10, generator=torch.Generator().manual_seed(5)) - 0.3).to(dtype)
    positions, intensity = SPIKES[name]

    def run(t, invert=False):
        twin = t.transforms.Spike if t is plane else volumes.spike.Spike
        op = twin(spikes_positions=np.array(positions), intensity=intensity)
        op = op.inverse() if invert else op
        return op(t.Subject(image=t.ScalarImage(tensor=x)))["image"].data

    for invert in (False, True):
        got, want = run(plane, invert), run(volumes, invert)
        assert got.dtype == want.dtype
        _close(got, want, dtype)


def test_neutral_parameters_leave_the_data():
    for op in (
        plane.transforms.Ghosting(num_ghosts=0, axis=0, intensity=0.5, restore=None),
        plane.transforms.Ghosting(num_ghosts=3, axis=0, intensity=0, restore=None),
        plane.transforms.Spike(spikes_positions=np.zeros((0, 3)), intensity=2),
        plane.transforms.Spike(spikes_positions=np.full((1, 3), 0.5), intensity=0),
    ):
        assert unchanged(op(subject(plane)), subject(plane))


RANDOM = {
    "RandomGhosting": lambda t: t.RandomGhosting(),
    "RandomSpike": lambda t: t.RandomSpike(),
}


@pytest.mark.parametrize("name", sorted(RANDOM))
def test_twins_meet_the_golden(name):
    got, want = replay_oracle(volumes, RANDOM[name])
    torch.testing.assert_close(got["image"].data, want["image"].data, rtol=0, atol=FFT_ATOL32)
    assert torch.equal(got["label"].data, want["label"].data)
    assert matches_golden(f"transform:{name}", [got["image"].data, got["label"].data])


@pytest.mark.parametrize("name", sorted(RANDOM))
def test_random_repeats_leaves_labels_and_p0_is_identity(name):
    a, b = scoped(RANDOM[name]), scoped(RANDOM[name])
    assert unchanged(a, b) and same_history(a.applied_transforms, b.applied_transforms)
    assert torch.equal(a["label"].data, subject(plane)["label"].data)
    assert not torch.equal(a["image"].data, subject(plane)["image"].data)
    assert unchanged(scoped(lambda t: getattr(t, name)(p=0)), subject(plane))


def test_ghosting_draw_distribution():
    t = plane.RandomGhosting(num_ghosts=(2, 6), intensity=(0.2, 0.8), restore=(0.1, 0.3))
    d = over_samples(
        lambda s: t.get_params((2, 6), (0, 1, 2), t.intensity_range, t.restore, s), 3000
    )
    ng, ax = np.array([v[0] for v in d]), np.array([v[1] for v in d])
    it, rs = np.array([v[2] for v in d]), np.array([v[3] for v in d])
    assert set(ng) == {2, 3, 4, 5, 6} and np.all(np.abs(np.bincount(ng)[2:] / 3000 - 0.2) < 0.03)
    assert np.all(np.abs(np.bincount(ax, minlength=3) / 3000 - 1 / 3) < 0.03)
    assert it.min() >= 0.2 and it.max() < 0.8 and abs(it.mean() - 0.5) < 0.02
    assert rs.min() >= 0.1 and rs.max() < 0.3 and abs(rs.mean() - 0.2) < 0.01


def test_spike_draw_distribution():
    t = plane.RandomSpike(num_spikes=(0, 3), intensity=(1, 3))
    d = over_samples(lambda s: t.get_params(t.num_spikes_range, t.intensity_range, s), 3000)
    counts = np.array([len(p) for p, _ in d])
    assert np.all(np.abs(np.bincount(counts) / 3000 - 0.25) < 0.03)
    pos = np.concatenate([p for p, _ in d if len(p)])
    assert pos.min() >= 0 and pos.max() < 1 and np.all(np.abs(pos.mean(0) - 0.5) < 0.02)
    it = np.array([i for _, i in d])
    assert it.min() >= 1 and it.max() < 3 and abs(it.mean() - 2) < 0.03


@parity_only("plane_python_steps", owner="crates/spectramr_io/src/py/classes/chain_api.rs")
def test_orientation_axes_are_a_python_step_on_mount_and_integer_axes_are_not():
    assert native.plane_python_steps(plane.RandomGhosting(axes=("R", 1))) == ["RandomGhosting"]
    assert native.plane_python_steps(plane.RandomGhosting(axes=(0, 1))) == []


def test_orientation_axes_are_a_type_error_without_inputs():
    with pytest.raises(TypeError, match="RandomGhosting: its Python inputs were not given"):
        native.plane_stage_apply(plane.RandomGhosting(axes=("R", 1)), None)


def test_a_direct_apply_on_integer_axes_builds_natively():
    t = plane.RandomGhosting(axes=(0, 1))
    with plane.draw_scope("s", seed=3):
        assert not unchanged(t.apply_transform(subject(plane)), subject(plane))


def _ghost_axes(make, n=60):
    """The axis each of ``n`` draws ghosts along, from the recorded ``Ghosting`` twin."""
    axes = []
    for i in range(n):
        out = make(i)
        rec = [h for h in out.applied_transforms if h[0] == "Ghosting"]
        axes.append(rec[-1][1]["axis"]["image"])
    return axes


def _plane_axes(axes, n=60):
    def make(i):
        with plane.draw_scope(f"s{i}", seed=3):
            return plane.RandomGhosting(axes=axes)(subject(plane))

    return _ghost_axes(make, n)


def _owner_axes(axes, n=60):
    def make(i):
        torch.manual_seed(i)
        return volumes.RandomGhosting(axes=axes)(subject(volumes))

    return _ghost_axes(make, n)


def test_named_axes_are_dropped_before_the_draw_as_the_owner_does():
    # torchio draws only over the integer axes; the plane keeps that behaviour.
    assert set(_owner_axes(("R", 1))) == set(_plane_axes(("R", 1))) == {1}
    assert set(_owner_axes((0, 1))) == set(_plane_axes((0, 1))) == {0, 1}


def test_all_named_axes_are_refused_naming_the_option():
    with pytest.raises(RuntimeError):
        volumes.RandomGhosting(axes=("R",))(subject(volumes))
    with (
        plane.draw_scope("s", seed=3),
        pytest.raises(
            ValueError,
            match=r"^RandomGhosting: axes \('R',\) has no integer axis after named axes are "
            r"dropped$",
        ),
    ):
        plane.RandomGhosting(axes=("R",))(subject(plane))


def test_ghosting_refuses_a_call_value_it_does_not_read():
    ghost = plane.transforms.Ghosting(num_ghosts=2, axis=0, intensity=0.5, restore=None)
    with pytest.raises(ValueError, match=r'^Ghosting has no option "orientation_checked"'):
        native.plane_stage_apply(ghost, subject(plane), {"orientation_checked": True})
