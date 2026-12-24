"""``NonCartesianSimulationTransform`` against ``data/transforms/non_cartesian.py`` (``torchkbnufft``)
with the owner's noise injected: the image and the samples within ``IMAGE_RTOL`` / ``KSPACE_RTOL`` of their peak,
the trajectory and DCF to float32 ulps, the target, keys and history as the owner's; native noise
is fixed per sample and refused outside a draw scope."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import assert_same, build, history, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.non_cartesian")


#: Of each output's peak, from the owner's own error against the exact non-uniform DFT (native's is
#: <= 4e-5): its samples worst 2.6e-3 (EPI, on the grid edge), its images 7.5e-4.
KSPACE_RTOL = 5e-3
IMAGE_RTOL = 2e-3
#: Trajectory and DCF: libm against SLEEF ``sin``/``cos``, a float64 DCF sum.
TRAJ_RTOL = 2e-6


def _entries(shape=(1, 32, 28, 2), dtype=torch.float32) -> dict:
    g = torch.Generator().manual_seed(0)
    x = torch.rand(shape, generator=g, dtype=torch.float64)
    if dtype.is_complex:
        x = torch.complex(x, torch.rand(shape, generator=g, dtype=torch.float64))
    return {"input": ("scalar", x.to(dtype)), "file_id": "f1", "slice_index": 2}


def _tols(want) -> dict:
    peak = lambda k: float(want[k].data.abs().max() if k == "input" else want[k].abs().max())  # noqa: E731
    return {
        "input": IMAGE_RTOL * peak("input"),
        "measured_kspace": KSPACE_RTOL * peak("measured_kspace"),
        "trajectory": TRAJ_RTOL * peak("trajectory"),
        "dcf": TRAJ_RTOL * peak("dcf"),
    }


def _owner(kw: dict, entries: dict):
    """The owner's output and the noise it drew (its ``torch.randn_like`` calls, recorded)."""
    def run(owner, owner_tio):
        drawn = []
        real = torch.randn_like

        def record(t, *a, **k):
            drawn.append(real(t, *a, **k))
            return drawn[-1]

        torch.randn_like = record
        try:
            out = owner.NonCartesianSimulationTransform(**kw)(build(owner_tio, entries))
        finally:
            torch.randn_like = real
        given = {}
        if drawn:
            nl = kw["noise_level"]
            noise = drawn[0] * nl + 1j * drawn[1] * nl
            given = {"noise": (noise.real.flatten().tolist(), noise.imag.flatten().tolist())}
        return out, given

    return twin_run(run, owner, owner_tio)


@pytest.mark.parametrize("pattern", ["radial", "golden_angle", "spiral", "epi"])
@pytest.mark.parametrize("acceleration", [2.0, 4.0])
def test_patterns_are_the_owners(pattern: str, acceleration: float) -> None:
    kw = {"pattern": pattern, "acceleration": acceleration}
    want, _ = _owner(kw, _entries())
    got = P.NonCartesianSimulationTransform(**kw)(build(T, _entries()))
    assert_same(want, got, atol=_tols(want))


@pytest.mark.parametrize(
    "dtype", [torch.float64, torch.complex64, torch.int16], ids=["f64", "c64", "i16"]
)
def test_dtypes_are_the_owners(dtype) -> None:
    e = _entries((2, 17, 21, 1), torch.float64)
    e["input"] = ("scalar", (e["input"][1] * 100).to(dtype))
    want, _ = _owner({"pattern": "radial"}, e)
    got = P.NonCartesianSimulationTransform(pattern="radial")(build(T, e))
    assert_same(want, got, atol=_tols(want))


def test_noise_is_the_owners_given_its_draws() -> None:
    kw = {"pattern": "spiral", "enable_noise": True, "noise_level": 0.05}
    want, given = _owner(kw, _entries())
    got = native.plane_stage_apply(
        P.NonCartesianSimulationTransform(**kw),
        build(T, _entries()),
        None,
        {"NonCartesianSimulationTransform": given},
    )
    assert_same(want, got, atol=_tols(want), history=False)


def test_an_existing_target_is_kept() -> None:
    e = {**_entries(), "target": ("scalar", torch.full((1, 32, 28, 2), 7.0))}
    want, _ = _owner({}, e)
    got = P.NonCartesianSimulationTransform()(build(T, e))
    assert_same(want, got, atol=_tols(want))


def test_history_is_the_owners() -> None:
    want, _ = _owner({"pattern": "radial"}, _entries())
    got = P.NonCartesianSimulationTransform(pattern="radial")(build(T, _entries()))
    assert history(got) == history(want)


def test_without_input_nothing_changes() -> None:
    e = {"other": ("scalar", torch.ones(1, 4, 4, 1)), "file_id": "f1"}
    want, _ = _owner({}, e)
    got = P.NonCartesianSimulationTransform()(build(T, e))
    assert_same(want, got)


def test_native_noise_is_fixed_per_sample_with_the_owners_std() -> None:
    kw = {"pattern": "radial", "acceleration": 1.0, "enable_noise": True, "noise_level": 0.5}
    clean = P.NonCartesianSimulationTransform(pattern="radial", acceleration=1.0)(
        build(T, _entries())
    )
    outs = []
    for fid in ("a", "a", "b"):
        with T.draw_scope(fid, pass_index=0, seed=1):
            out = P.NonCartesianSimulationTransform(**kw)(build(T, _entries()))
        outs.append(out["measured_kspace"])
    assert torch.equal(outs[0], outs[1]) and not torch.equal(outs[0], outs[2])
    noise = outs[0] - clean["measured_kspace"]
    for part in (noise.real, noise.imag):
        assert abs(float(part.std()) - 0.5) < 0.05 and abs(float(part.mean())) < 0.05


def test_noise_outside_a_draw_scope_raises() -> None:
    t = P.NonCartesianSimulationTransform(enable_noise=True, noise_level=0.1)
    with pytest.raises(RuntimeError, match="draw_scope"):
        t(build(T, _entries()))


def test_an_im_size_that_disagrees_raises_the_owners_error() -> None:
    with pytest.raises(ValueError) as want:
        owner.NonCartesianSimulationTransform(im_size=(30, 28))(build(owner_tio, _entries()))
    with pytest.raises(ValueError) as got:
        P.NonCartesianSimulationTransform(im_size=(30, 28))(build(T, _entries()))
    assert str(got.value) == str(want.value)


def test_an_unknown_pattern_raises_the_owners_error() -> None:
    with pytest.raises(ValueError) as want:
        owner.NonCartesianSimulationTransform(pattern="rosette")(build(owner_tio, _entries()))
    with pytest.raises(ValueError) as got:
        P.NonCartesianSimulationTransform(pattern="rosette")
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("kw", [{"acceleration": 64.0}, {"acceleration": 0.0}, {"num_arms": 3}])
def test_unserved_options_raise_by_name(kw: dict) -> None:
    with pytest.raises(ValueError, match=r"acceleration|keywords"):
        P.NonCartesianSimulationTransform(pattern="radial", **kw)(build(T, _entries()))


def test_the_simulated_keys_reach_a_training_patch() -> None:
    # Keys the stage adds are carried by every patch a sampler cuts, with the copied target an image.
    x = torch.rand(1, 32, 32, 2)
    with T.draw_scope("s", pass_index=0, seed=1):
        out = P.NonCartesianSimulationTransform(pattern="spiral", im_size=(32, 32))(
            build(T, {"input": ("scalar", x), "file_id": "f", "slice_index": 0})
        )
        patch = next(iter(T.UniformSampler((32, 32, 1))(out)))
    assert {"measured_kspace", "trajectory", "dcf", "target"} <= set(patch.keys())
    assert isinstance(patch["target"], T.Image)
