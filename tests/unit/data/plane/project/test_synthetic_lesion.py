"""``SyntheticLesionTransform`` against ``data/transforms/synthetic_lesion.py`` with the owner's draws
injected (centres, radii, amplitudes scripted through ``torch.randint``/``rand``/``randn``): the
output agrees to 1e-5 relative (libm ``exp`` against torch's SLEEF); refusals are the owner's;
native draws are fixed per sample across passes."""

from __future__ import annotations

from collections import deque

import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.synthetic_lesion")

SHAPE = (1, 8, 8, 4)


def _entries(file_id: str = "f1"):
    # Deterministic, and built without torch's random draws (the test scripts those).
    n = SHAPE[1] * SHAPE[2] * SHAPE[3]
    x = ((torch.arange(n) % 7).float() / 7.0 + 0.1).reshape(SHAPE)
    return {"input": ("scalar", x), "file_id": file_id}


def _script(monkeypatch, owner, centres, radii_u, zs):
    """Scripted draws in the owner's call order: per lesion, three randint centres, one rand
    (radius), one randn (amplitude, when the jitter is positive)."""
    ints, rands, normals = deque(), deque(), deque()
    for c, u, z in zip(centres, radii_u, zs, strict=True):
        ints.extend(c)
        rands.append(u)
        normals.append(z)

    real = (torch.randint, torch.rand, torch.randn)

    # Only the owner's generator-keyed draws are scripted; every other call is the real one.
    def fake_randint(low, high, size, generator=None):
        if generator is None:
            return real[0](low, high, size)
        return torch.tensor([ints.popleft()])

    def fake_rand(*size, generator=None):
        if generator is None:
            return real[1](*size)
        return torch.tensor([rands.popleft()], dtype=torch.float32)

    def fake_randn(*size, generator=None):
        if generator is None:
            return real[2](*size)
        return torch.tensor([normals.popleft()], dtype=torch.float32)

    monkeypatch.setattr(owner.torch, "randint", fake_randint)
    monkeypatch.setattr(owner.torch, "rand", fake_rand)
    monkeypatch.setattr(owner.torch, "randn", fake_randn)


def _scripted_owner(centres, radii_u, zs, kw, e):
    """The owner's output under the scripted draws."""

    def run(owner, owner_tio):
        with pytest.MonkeyPatch.context() as monkeypatch:
            _script(monkeypatch, owner, centres, radii_u, zs)
            return owner.SyntheticLesionTransform(**kw)(build(owner_tio, e))

    return twin_run(run, owner, owner_tio)


def _frac(c, n):
    return [c[d] / max(SHAPE[d + 1] - 1, 1) for d in range(3)]


@pytest.mark.parametrize("lesion_type", ["wmh", "stroke_acute", "tumour_core", "edema"])
@pytest.mark.parametrize("n_lesions", [1, 2])
def test_the_lesion_is_the_owners_given_its_draws(monkeypatch, lesion_type, n_lesions):
    centres = [(2, 5, 1), (6, 1, 3)][:n_lesions]
    radii_u = [0.3, 0.8][:n_lesions]
    zs = [0.5, -0.2][:n_lesions]
    kw = {"lesion_type": lesion_type, "n_lesions": n_lesions, "intensity_jitter": 0.1}
    e = _entries()
    want = _scripted_owner(centres, radii_u, zs, kw, e)
    lesions = []
    for c, u, z in zip(centres, radii_u, zs, strict=True):
        radius = 3.0 + (8.0 - 3.0) * u
        lesions.append([*_frac(c, SHAPE), radius, 1.0 + 0.1 * z])
    got = native.plane_stage_apply(
        P.SyntheticLesionTransform(**kw),
        build(T, e),
        None,
        {"SyntheticLesionTransform": {"lesions": torch.tensor(lesions, dtype=torch.float64)}},
    )
    assert_same(want, got, atol={"input": 1e-5}, history=False)


@pytest.mark.parametrize("jitter", [0.0, 0.1, 0.5])
def test_the_amplitude_jitter_is_the_owners_given_its_draws(monkeypatch, jitter):
    centres, radii_u, zs = [(2, 5, 1), (6, 1, 3)], [0.3, 0.8], [0.5, -1.3]
    kw = {
        "n_lesions": 2,
        "radius_voxels": [3.0, 8.0],
        "intensity_jitter": jitter,
        "keys": ["input", "target"],
    }
    e = _entries()
    e["target"] = ("scalar", e["input"][1] * 0.5 + 0.05)
    want = _scripted_owner(centres, radii_u, zs, kw, e)
    amps = [1.0 + jitter * z if jitter > 0 else 1.0 for z in zs]
    lesions = [
        [*_frac(c, SHAPE), 3.0 + 5.0 * u, a] for c, u, a in zip(centres, radii_u, amps, strict=True)
    ]
    got = native.plane_stage_apply(
        P.SyntheticLesionTransform(**kw),
        build(T, e),
        None,
        {"SyntheticLesionTransform": {"lesions": torch.tensor(lesions, dtype=torch.float64)}},
    )
    assert_same(want, got, atol={"input": 1e-5, "target": 1e-5}, history=False)


def test_the_jitter_moves_only_the_amplitude_of_a_keyed_draw():
    outs = []
    for jitter in (0.0, 0.5, 0.5):
        with T.draw_scope("s", pass_index=0, seed=1):
            lesion = P.SyntheticLesionTransform(run_seed=2, intensity_jitter=jitter)
            outs.append(lesion(build(T, _entries()))["input"].data)
    assert torch.equal(outs[1], outs[2]) and not torch.equal(outs[0], outs[1])


def test_a_draw_outside_a_draw_scope_raises():
    with pytest.raises(RuntimeError, match="draw_scope"):
        P.SyntheticLesionTransform(run_seed=2)(build(T, _entries()))


def test_native_lesions_are_fixed_per_sample_and_differ_between_samples():
    outs = []
    for fid, p in (("a", 0), ("a", 1), ("b", 0)):
        with T.draw_scope("s", pass_index=p, seed=1):
            out = P.SyntheticLesionTransform(run_seed=2)(build(T, _entries(fid)))
        outs.append(out["input"].data)
    assert torch.equal(outs[0], outs[1]) and not torch.equal(outs[0], outs[2])


def test_refusals_are_the_owners():
    for kw in ({"lesion_type": "nope"}, {"n_lesions": 0}, {"intensity_jitter": -1.0}):
        with pytest.raises(ValueError) as want:
            owner.SyntheticLesionTransform(**kw)
        with pytest.raises(ValueError) as got:
            P.SyntheticLesionTransform(**kw)
        assert str(got.value) == str(want.value)


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"lesion_type": {"d_rho": 0.1}}, "custom lesion_type must contain 'd_t1'; got ['d_rho']."),
        ({"radius_voxels": (0.0, 5.0)}, "radius_voxels must be positive; got (0.0, 5.0)"),
    ],
)
def test_construction_refusals_carry_the_owners_messages(kw, message):
    with pytest.raises(ValueError) as got:
        P.SyntheticLesionTransform(**kw)
    assert str(got.value) == message


def test_a_complete_custom_shift_dict_and_the_stored_options_are_accepted():
    P.SyntheticLesionTransform(lesion_type={"d_rho": 0.0, "d_t1": 100.0, "d_t2": 50.0})
    t = P.SyntheticLesionTransform(
        lesion_type="wmh", n_lesions=3, radius_voxels=(2.0, 5.0), intensity_jitter=0.2, seed=42
    )
    assert (t.n_lesions, t.radius_voxels, t.intensity_jitter) == (3, (2.0, 5.0), 0.2)
