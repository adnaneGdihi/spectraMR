"""``HomomorphicBiasField{Decomposition,Correction}`` against
``data/transforms/homomorphic_bias_field.py``: outputs to the rounding of torch's float32
``conv2d`` (``k^2`` products summed in oneDNN's order), ``log``/``exp`` and float32 channel sums;
added images, keys, messages and refusals as the owner's."""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane.project as P
from tests.unit.data.plane._frozen_twin import twin
from tests.unit.data.plane.project._parity import assert_same, build, owner_tio
from tests.unit.data.plane.project._parity import plane as T

owner = twin(__name__, "spectramr.data.transforms.homomorphic_bias_field")

# float32: a k^2-term float32 sum of terms bounded by max|log x| (~10) plus one log/exp ulp.
TOL32, TOL64 = 2e-5, 1e-12


def _entries(dtype=torch.float32, shape=(2, 24, 20, 3)):
    g = torch.Generator().manual_seed(sum(shape))
    x = torch.rand(*shape, generator=g, dtype=torch.float64) * 5
    x[:, :4] *= 0.001  # a dark band: background for the correction's foreground mask
    if dtype.is_complex:
        x = torch.complex(x, x.flip(1))
    return {"input": ("scalar", x.to(dtype)), "other": ("scalar", x[:1].abs().float())}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.complex64])
@pytest.mark.parametrize("kw", [{}, {"smoothness": 2.5, "kernel_size": 7, "epsilon": 0.01}])
def test_decomposition_is_the_owners(kw, dtype):
    e = _entries(dtype)
    kw = {"image_key": "input", **kw}
    want = owner.HomomorphicBiasFieldDecomposition(**kw)(build(owner_tio, e))
    got = P.HomomorphicBiasFieldDecomposition(**kw)(build(T, e))
    tol = TOL64 if dtype == torch.float64 else TOL32
    assert_same(want, got, atol={"log_bias": tol, "log_anatomy": tol})


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "kw", [{}, {"smoothness": 3.0, "kernel_size": 9, "foreground_fraction": 0.3}]
)
def test_correction_is_the_owners(kw, dtype):
    e = _entries(dtype)
    want = owner.HomomorphicBiasFieldCorrection(**kw)(build(owner_tio, e))
    got = P.HomomorphicBiasFieldCorrection(**kw)(build(T, e))
    tol = TOL64 if dtype == torch.float64 else TOL32
    assert_same(want, got, atol={"input": tol * 5, "input_log_bias": tol})


def test_disabled_decomposition_is_a_no_op():
    e = _entries()
    want = owner.HomomorphicBiasFieldDecomposition(enabled=False)(build(owner_tio, e))
    assert_same(want, P.HomomorphicBiasFieldDecomposition(enabled=False)(build(T, e)))


@pytest.mark.parametrize(
    "cls, kw, dtype",
    [
        ("HomomorphicBiasFieldDecomposition", {}, torch.float32),
        ("HomomorphicBiasFieldCorrection", {"image_key": "absent"}, torch.float32),
        ("HomomorphicBiasFieldCorrection", {}, torch.complex64),
    ],
)
def test_apply_refusals_are_the_owners(cls, kw, dtype):
    raised = []
    for tio, mod in ((owner_tio, owner), (T, P)):
        with pytest.raises(Exception) as e:
            getattr(mod, cls)(**kw)(build(tio, _entries(dtype)))
        raised.append((type(e.value), str(e.value)))
    assert raised[0] == raised[1]


@pytest.mark.parametrize(
    "cls, kw",
    [
        ("HomomorphicBiasFieldDecomposition", {"smoothness": 0}),
        ("HomomorphicBiasFieldDecomposition", {"kernel_size": 4}),
        ("HomomorphicBiasFieldCorrection", {"foreground_fraction": 1.0}),
        ("HomomorphicBiasFieldCorrection", {"kernel_size": 6}),
    ],
)
def test_constructor_checks_are_the_owners(cls, kw):
    msgs = []
    for mod in (owner, P):
        with pytest.raises(ValueError) as e:
            getattr(mod, cls)(**kw)
        msgs.append(str(e.value))
    assert msgs[0] == msgs[1]


def test_integer_images_are_refused_by_name():
    e = {"input": ("scalar", torch.ones(1, 5, 5, 1, dtype=torch.int16))}
    with pytest.raises(TypeError, match="on the plane reads float32"):
        P.HomomorphicBiasFieldCorrection()(build(T, e))
