"""The ``project+`` golden inputs give the Python owner's result on the plane: what the parity files
asserted, re-asserted on exactly the inputs (and given draws) the goldens pin. Bitwise where the
parity file was bitwise, otherwise its tolerance. Bucket C: deleted with the owners at the switch."""

from __future__ import annotations

from collections import deque
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
import torch

import spectramr.data.plane.project as P
import tests.unit.data.plane._golden_det as D
import tests.unit.data.plane._golden_draws as R
from spectramr.data.plane._native import native
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import (
    assert_same,
    build,
    canonical_nan,
    history,
    owner_tio,
)
from tests.unit.data.plane.project._parity import plane as T
from tests.utils.tkbn_oracle import needs_tkbn

ROT_RTOL_PER_PX = 4 * torch.finfo(torch.float32).eps
PULL_RTOL, F64_RTOL, DISP_RTOL = 1e-5, 5e-6, 1e-6
MRF_RTOL = 2e-3


def _bytes(t):
    return canonical_nan(t).contiguous().reshape(-1).view(torch.uint8)


def _same_error(owner_fn, plane_fn):
    with pytest.raises(Exception) as want:
        owner_fn()
    with pytest.raises(type(want.value)) as got:
        plane_fn()
    assert str(got.value) == str(want.value)


@pytest.mark.parametrize("dtype", D.NORM_DTYPES)
@pytest.mark.parametrize("mean, std", D.NORM_PAIRS)
def test_normalize(dtype, mean, std):
    owner = twin(__name__, "spectramr.data.transforms.transforms")

    want = owner.NormalizeTransform(mean, std)(D.norm_x(dtype))
    got = P.NormalizeTransform(mean, std)(D.norm_x(dtype))
    assert want.dtype == got.dtype and torch.equal(_bytes(want), _bytes(got))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("normalize", [True, False])
def test_graph_full_grid(dtype, normalize):
    owner = twin(__name__, "spectramr.data.transforms.graph_transform")

    kw = {"max_nodes": 10**6, "normalize_coords": normalize}
    want = owner.GraphEncodingTransform(**kw)(build(owner_tio, D.graph_entries(dtype)))
    got = P.GraphEncodingTransform(**kw)(build(T, D.graph_entries(dtype)))
    assert_same(want, got, history=False)


@pytest.mark.parametrize("name", sorted(D.GRAPH_INPUTS))
def test_graph_inputs(name):
    owner = twin(__name__, "spectramr.data.transforms.graph_transform")

    e = {"kspace": ("scalar", D.GRAPH_INPUTS[name]()), "file_id": "f1"}
    want = owner.GraphEncodingTransform(max_nodes=10**6)(build(owner_tio, e))
    assert_same(want, P.GraphEncodingTransform(max_nodes=10**6)(build(T, e)), history=False)


@pytest.mark.parametrize("case", sorted(D.ECHO_CASES))
def test_multi_echo(case, tmp_path):
    owner = twin(__name__, "spectramr.data.transforms.multi_echo")

    with nullcontext(str(tmp_path)) as root:
        d = Path(root) / case
        d.mkdir()
        paths = [D.write_echo(d, seed=k + 1, **D.ECHO_CASES[case]) for k in range(3)]
        e = D.echo_entries(paths, D.echo_te(case))
        assert_same(owner.BundleMultiEcho()(build(owner_tio, e)), P.BundleMultiEcho()(build(T, e)))


@pytest.mark.parametrize("te, channels, validate", D.ECHO_NO_SIBLINGS)
def test_multi_echo_without_siblings(te, channels, validate):
    owner = twin(__name__, "spectramr.data.transforms.multi_echo")

    e = D.echo_entries(None, te, channels)
    want = owner.BundleMultiEcho(validate_metadata=validate)(build(owner_tio, e))
    assert_same(want, P.BundleMultiEcho(validate_metadata=validate)(build(T, e)))


def test_multi_echo_errors_and_double(tmp_path):
    from spectramr.data.precision import PrecisionPlan, configure_precision

    owner = twin(__name__, "spectramr.data.transforms.multi_echo")

    with nullcontext(str(tmp_path)) as root:
        two = [D.write_echo(root, (6, 5, 4), np.float32, seed=k + 1) for k in range(2)]
        bad = [two[0], D.write_echo(root, (6, 4, 4), np.float32, 9)]
        for e in (D.echo_entries(two, te=[1.0, 2.0, 3.0]), D.echo_entries(bad)):
            _same_error(
                lambda e=e: owner.BundleMultiEcho()(build(owner_tio, e)),
                lambda e=e: P.BundleMultiEcho()(build(T, e)),
            )
        d = Path(root) / "double"
        d.mkdir()
        ints = [D.write_echo(d, (6, 5, 4), np.int16, seed=k + 1) for k in range(2)]
        try:
            configure_precision(PrecisionPlan(mode="double"))
            e = D.echo_entries(ints)
            assert_same(
                owner.BundleMultiEcho()(build(owner_tio, e)), P.BundleMultiEcho()(build(T, e))
            )
        finally:
            configure_precision(PrecisionPlan())


@pytest.mark.parametrize("shape", D.HW_SHAPES)
@pytest.mark.parametrize("dtype", D.HW_DTYPES)
@pytest.mark.parametrize("jacobian", [False, True])
def test_hardware_unwarp(shape, dtype, jacobian, tmp_path):
    owner = twin(__name__, "spectramr.data.transforms.hardware_unwarp")

    with nullcontext(str(tmp_path)) as root:
        art = D.hw_artifact(root)
        kw = {"apply_jacobian": jacobian, "chunk_size": 17}
        want = owner.HardwareUnwarp(art, **kw)(D.hw_build(D.hw_entries(dtype, shape), owner_tio))
        got = P.HardwareUnwarp(art, **kw)(D.hw_build(D.hw_entries(dtype, shape)))
    disp = want["hardware_warp_displacement"].data
    assert float(disp.abs().max()) > 0.05
    peak = float(want["input"].data.abs().max())
    double = dtype in (torch.float64, torch.complex128)
    atol = {
        "input": (F64_RTOL if double else PULL_RTOL) * peak,
        "hardware_warp_displacement": DISP_RTOL * float(disp.abs().max()),
    }
    assert_same(want, got, atol=atol)
    assert history(got) == history(want)


def test_hardware_unwarp_errors(tmp_path):
    owner = twin(__name__, "spectramr.data.transforms.hardware_unwarp")

    with nullcontext(str(tmp_path)) as root:
        art, held = D.hw_artifact(root), D.hw_artifact(root, held=True)
        for a, kw in (((held,), {}), ((art,), {"chunk_size": 0})):
            _same_error(
                lambda a=a, kw=kw: owner.HardwareUnwarp(*a, **kw),
                lambda a=a, kw=kw: P.HardwareUnwarp(*a, **kw),
            )
        for kw, e in D.HW_APPLY_ERRORS.values():
            _same_error(
                lambda kw=kw, e=e: owner.HardwareUnwarp(art, **kw)(build(owner_tio, e)),
                lambda kw=kw, e=e: P.HardwareUnwarp(art, **kw)(build(T, e)),
            )


@needs_tkbn
@pytest.mark.parametrize("name", [*D.SPIRAL_CASES, "target"])
def test_spiral(name):
    owner = twin(__name__, "spectramr.data.transforms.spiral_trajectory_sim")

    kw, shape, dtype = D.SPIRAL_CASES.get(name, ({}, (1, 32, 28, 2), torch.float32))
    kw = {**D.SPIRAL_KW, **kw}
    e = D.spiral_entries(shape, dtype, target=name == "target")
    want = owner.MRFSpiralTrajectorySimulation(**kw)(build(owner_tio, e))
    got = P.MRFSpiralTrajectorySimulation(**kw)(build(T, e))
    assert_same(want, got, atol={"input": MRF_RTOL * float(want["input"].data.abs().max())})
    assert history(got) == history(want)


@pytest.mark.parametrize("bad", D.SPIRAL_BAD)
def test_spiral_option_errors(bad):
    owner = twin(__name__, "spectramr.data.transforms.spiral_trajectory_sim")

    kw = {**D.SPIRAL_KW, **bad}
    _same_error(
        lambda: owner.MRFSpiralTrajectorySimulation(**kw),
        lambda: P.MRFSpiralTrajectorySimulation(**kw),
    )


@pytest.mark.parametrize("name", sorted(R.JR_CASES))
def test_joint_rotation_given_its_element(name):
    owner = twin(__name__, "spectramr.data.transforms.joint_rotation")

    group, dtype, shape, (angle, shift) = R.JR_CASES[name]
    t = owner.JointKSpaceImageRotation(**R.jr_kw(group))
    t._draw_element = lambda gen: (angle, shift)
    e = R.jr_entries(dtype, shape)
    want = t(build(owner_tio, e))
    stage = P.JointKSpaceImageRotation(**R.jr_kw(group))
    got = native.plane_stage_apply(stage, build(T, e), None, R.jr_given(angle, shift))
    rtol = ROT_RTOL_PER_PX * max(shape[1], shape[2])
    atol = {"input": rtol * float(want["input"].data.abs().max()), "mri": rtol * 2.0}
    assert_same(want, got, atol=atol, history=False)


def test_joint_rotation_errors():
    owner = twin(__name__, "spectramr.data.transforms.joint_rotation")

    for kw in R.JR_BAD:
        _same_error(
            lambda kw=kw: owner.JointKSpaceImageRotation(**kw),
            lambda kw=kw: P.JointKSpaceImageRotation(**kw),
        )
    for name in ("int64", "negative_shift"):
        kw, make = R.JR_APPLY_ERRORS[name]
        e = {"input": ("scalar", make()), "file_id": "f1"}

        def plane(kw=kw, e=e):
            with T.draw_scope("f1", seed=1):
                P.JointKSpaceImageRotation(**kw, run_seed=0)(build(T, e))

        _same_error(
            lambda kw=kw, e=e: owner.JointKSpaceImageRotation(**kw)(build(owner_tio, e)), plane
        )


def _script(monkeypatch, owner, centres, radii_u, zs):
    """The owner's generator-keyed draws, in its call order: three randint centres, one rand
    (radius), one randn (amplitude) per lesion."""
    ints = deque(i for c in centres for i in c)
    rands, normals = deque(radii_u), deque(zs)
    real = (torch.randint, torch.rand, torch.randn)

    def randint(low, high, size, generator=None):
        return real[0](low, high, size) if generator is None else torch.tensor([ints.popleft()])

    def rand(*size, generator=None):
        if generator is None:
            return real[1](*size)
        return torch.tensor([rands.popleft()], dtype=torch.float32)

    def randn(*size, generator=None):
        if generator is None:
            return real[2](*size)
        return torch.tensor([normals.popleft()], dtype=torch.float32)

    monkeypatch.setattr(owner.torch, "randint", randint)
    monkeypatch.setattr(owner.torch, "rand", rand)
    monkeypatch.setattr(owner.torch, "randn", randn)


@pytest.mark.parametrize("name", sorted(R.LESION_CASES))
def test_synthetic_lesion_given_its_draws(name, monkeypatch):
    owner = twin(__name__, "spectramr.data.transforms.synthetic_lesion")

    kw, centres, radii_u, zs = R.LESION_CASES[name]
    e = R.lesion_entries(target="target" in kw.get("keys", ()))
    given = R.lesion_given(kw, centres, radii_u, zs)
    got = native.plane_stage_apply(P.SyntheticLesionTransform(**kw), build(T, e), None, given)
    _script(monkeypatch, owner, centres, radii_u, zs)
    want = owner.SyntheticLesionTransform(**kw)(build(owner_tio, e))
    assert_same(want, got, atol={"input": 1e-5, "target": 1e-5}, history=False)


def test_synthetic_lesion_refusals():
    owner = twin(__name__, "spectramr.data.transforms.synthetic_lesion")

    for kw in R.LESION_BAD:
        _same_error(
            lambda kw=kw: owner.SyntheticLesionTransform(**kw),
            lambda kw=kw: P.SyntheticLesionTransform(**kw),
        )
