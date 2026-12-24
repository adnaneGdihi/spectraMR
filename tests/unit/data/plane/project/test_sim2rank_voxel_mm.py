"""The Sim2Rank stage supplies ``voxel_mm`` from the image's affine, as the owner's ``_geometry``.

D64 ``gfactor_noise`` and D65 ``pi_residual_aliasing`` run through the stage with the owner's
kernel draws injected and match the owner at the tolerances of spectramr_io's ``tests/test_degrade_sense.py``
(``G_RTOL`` of the noise term, ``PI_RTOL`` of the residual). A degenerate affine raises naming the
spacing, for every op, as the owner's geometry check does."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import spectramr.data.plane.project as P
from spectramr.data.plane._native import native
from spectramr.data.plane_spec.pe_layout import pe_axis_of_plane_dim, tio_to_canonical
from spectramr.infrastructure.physics.degradations._common import _generator, derive_axis_seed
from spectramr.infrastructure.physics.per_sample_rng import per_sample_normal_pair, per_sample_rand
from tests.unit.data.plane._frozen_twin import twin, twin_run
from tests.unit.data.plane.project._parity import owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.sim2rank_degradation")

THETA, MASTER, COILS = 0.4, 12345, 4
G_RTOL, PI_RTOL, FFT_RTOL = 1e-5, 5e-4, 1e-6
CPU = torch.device("cpu")


def _affine(sx, sy, sz):
    return np.diag([sx, sy, sz, 1.0])


def _subject(tio, affine):
    g = torch.Generator().manual_seed(0)
    shape = (COILS, 16, 12, 2)
    x = torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))
    image = tio.ScalarImage(tensor=x.to(torch.complex64), affine=affine)
    return tio.Subject({"input": image, "file_id": "f0"})


def _draws(axis, pe, subject):
    """The owner's kernel draws for ``MASTER``, in its canonical ``(D, C, PE, RO)`` layout."""
    pe_axis, _ = pe_axis_of_plane_dim(pe)
    x = tio_to_canonical(subject["input"].data, pe_axis)[0].transpose(0, 1)
    b, c, h, w = x.shape
    seed = derive_axis_seed(MASTER, axis)
    csm = per_sample_rand(
        b, c, 8, generator=_generator(CPU, derive_axis_seed(seed, "csm")), device=CPU
    )
    if axis == "gfactor_noise":
        gen = _generator(CPU, derive_axis_seed(seed, "noise"))
        re, im = per_sample_normal_pair(b, c, 1, h, w, generator=gen, device=CPU)
        return {"csm": csm.numpy(), "re": re.numpy(), "im": im.numpy()}
    gen = _generator(CPU, derive_axis_seed(seed, "eps"))
    eps = per_sample_rand(b * c, 4, 4, generator=gen, device=CPU)
    return {"csm": csm.numpy(), "eps": eps.numpy()}


def _owner_out(axis, pe, kwargs, affine, monkeypatch):
    def run(owner, owner_tio):
        with pytest.MonkeyPatch.context() as monkeypatch:
            monkeypatch.setattr(
                owner.Sim2RankDegradationTransform, "_draw", lambda self, subject: (THETA, MASTER)
            )
            stage = owner.Sim2RankDegradationTransform(
                axis=axis, theta=THETA, phase_encode_axis=pe, axis_kwargs=kwargs
            )
            return stage(_subject(owner_tio, affine))["input"].data

    return twin_run(run, owner, owner_tio)


@pytest.mark.parametrize("pe", [-1, -2])
@pytest.mark.parametrize("affine", [_affine(1.0, 1.2, 2.0), _affine(0.9, 2.5, 3.0)])
@pytest.mark.parametrize(
    "axis, kwargs, rtol",
    [
        ("gfactor_noise", {"n_coils": COILS}, G_RTOL),
        ("pi_residual_aliasing", {}, PI_RTOL),
    ],
)
def test_the_sense_ops_run_through_the_stage_and_match_the_owner(
    axis, kwargs, rtol, affine, pe, monkeypatch
):
    want = _owner_out(axis, pe, kwargs, affine, monkeypatch)
    subject = _subject(T, affine)
    x = subject["input"].data.clone()
    stage = P.Sim2RankDegradationTransform(
        axis=axis, theta=THETA, phase_encode_axis=pe, axis_kwargs=kwargs
    )
    given = {"theta": THETA, "master_seed": MASTER, "draws": _draws(axis, pe, subject)}
    got = native.plane_stage_apply(stage, subject, None, {"Sim2RankDegradationTransform": given})[
        "input"
    ].data
    term = (want - x).abs().max()
    assert term > 0
    assert (got - want).abs().max() / term <= rtol


def test_other_voxel_ops_run_through_the_stage(monkeypatch):
    affine = _affine(1.0, 1.2, 2.0)
    want = _owner_out("gradient_delay", -1, {}, affine, monkeypatch)
    stage = P.Sim2RankDegradationTransform(axis="gradient_delay", theta=THETA, phase_encode_axis=-1)
    given = {"theta": THETA, "master_seed": MASTER}
    got = native.plane_stage_apply(
        stage, _subject(T, affine), None, {"Sim2RankDegradationTransform": given}
    )["input"].data
    assert (got - want).abs().max() <= FFT_RTOL * want.abs().max()


@pytest.mark.parametrize("axis, kwargs", [("gfactor_noise", {"n_coils": COILS}), ("gibbs", {})])
def test_a_degenerate_affine_raises_naming_the_spacing(axis, kwargs):
    stage = P.Sim2RankDegradationTransform(
        axis=axis, theta=THETA, phase_encode_axis=-1, axis_kwargs=kwargs
    )
    given = {"theta": THETA, "master_seed": MASTER}
    with pytest.raises(ValueError, match="voxel_mm is not derivable"):
        native.plane_stage_apply(
            stage,
            _subject(T, _affine(1.0, 0.0, 2.0)),
            None,
            {"Sim2RankDegradationTransform": given},
        )
