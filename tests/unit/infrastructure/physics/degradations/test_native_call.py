"""``call_native``: the order of its checks, the kwargs split, voxel and domain handling."""

from __future__ import annotations

from typing import cast

import pytest
import torch

from spectramr.infrastructure.physics.degradations import native_call as nc
from spectramr.infrastructure.physics.degrade_seam import UnsupportedDegradationError

C = nc.NativeDomain


@pytest.fixture
def seen(monkeypatch):
    """Declare three throwaway axes and replace the seam with a recorder returning ``x + 1``."""
    monkeypatch.setattr(nc, "_DECLARED", dict(nc._DECLARED))
    for axis, dom, voxel in (("t_c", C.COMPLEX, False), ("t_r", C.KEEP_REAL, False),
                             ("t_m", C.MAGNITUDE, True)):  # fmt: skip
        nc.native_axis(axis, domain=dom, reads_voxel=voxel)(lambda: None)
    calls = []

    def fake(source, axis, x, theta, master, *, options=None, inputs=None):
        calls.append({"axis": axis, "x": x, "theta": theta, "master": master,
                      "options": options, "inputs": inputs})  # fmt: skip
        return x - 1.0

    monkeypatch.setattr(nc, "degrade_axis", fake)
    return calls


def _x(dtype=torch.complex64):
    return torch.ones(1, 1, 4, 4, dtype=dtype)


def test_an_undeclared_axis_is_a_lookup_error(seen):
    with pytest.raises(LookupError, match="nope"):
        nc.call_native("nope", _x(), 0.5, 1)


def test_the_lookup_comes_before_the_dtype_check(seen):
    with pytest.raises(LookupError):
        nc.call_native("nope", _x(torch.float64), 0.5, 1)


def test_float64_is_refused_naming_the_axis(seen):
    with pytest.raises(UnsupportedDegradationError, match="t_c"):
        nc.call_native("t_c", _x(torch.float64), 0.5, 1)
    assert not seen


@pytest.mark.parametrize(("theta", "want"), [(-3.0, 0.0), (0.25, 0.25), (7.0, 1.0)])
def test_theta_is_clamped_to_the_unit_interval(seen, theta, want):
    nc.call_native("t_c", _x(), theta, 2)
    assert seen[0]["theta"] == want


def test_kwargs_split_into_options_and_tensor_inputs(seen):
    m = torch.zeros(2)
    nc.call_native("t_c", _x(), 0.5, 4, gain=2.0, mode="a", fat_map=m, qmaps={"t1": m, "pd": m})
    assert seen[0]["options"] == {"gain": 2.0, "mode": "a"}
    assert set(seen[0]["inputs"]) == {"fat_map", "qmaps.t1", "qmaps.pd"}
    assert seen[0]["master"] == 4


def test_an_empty_split_hands_the_seam_none(seen):
    nc.call_native("t_c", _x(), 0.5, 1)
    assert seen[0]["options"] is None and seen[0]["inputs"] is None


def test_a_bool_option_is_refused():
    with pytest.raises(ValueError, match="not a bool"):
        nc.split_kwargs("t_c", {"flag": True})


def test_a_mapping_of_non_tensors_is_refused():
    with pytest.raises(ValueError, match="not tensors"):
        nc.split_kwargs("t_c", {"qmaps": {"t1": 3.0}})


def test_voxel_mm_is_an_input_only_for_a_voxel_axis(seen):
    nc.call_native("t_m", _x(), 0.5, 1, voxel_mm=None)
    assert seen[0]["inputs"] == {"voxel_mm": None}
    with pytest.raises(ValueError, match="reads no voxel size"):
        nc.call_native("t_c", _x(), 0.5, 1, voxel_mm=(1.0, 1.0))


def test_a_real_input_is_lifted_to_complex_for_the_seam(seen):
    nc.call_native("t_c", _x(torch.float32), 0.5, 1)
    assert seen[0]["x"].dtype == torch.complex64


def test_the_domains(seen):
    real, cplx = _x(torch.float32), _x()
    assert nc.call_native("t_c", real, 0.5, 1).is_complex()
    out = nc.call_native("t_r", real, 0.5, 1)
    assert out.dtype == torch.float32 and out.is_contiguous()
    assert nc.call_native("t_r", cplx, 0.5, 1).is_complex()
    mag = nc.call_native("t_m", cplx - 1.0, 0.5, 1, voxel_mm=None)
    assert not mag.is_complex() and float(mag.min()) >= 0.0


def test_a_second_declaration_of_an_axis_is_refused(seen):
    with pytest.raises(ValueError, match="declared twice"):
        nc.native_axis("t_c", domain=C.COMPLEX)(lambda: None)


def test_the_tag_names_the_axis_and_returns_the_function_unchanged(seen):
    def fn():
        return 1

    assert nc.native_axis("t_new", domain=C.COMPLEX)(fn) is fn
    assert nc.native_axis_of(fn) == "t_new" and "t_new" in nc.declared_native_axes()


def test_a_domain_must_be_a_native_domain():
    with pytest.raises(ValueError, match="NativeDomain"):
        nc.native_axis("t_bad", domain=cast("nc.NativeDomain", "complex"))


def test_a_tensor_requiring_grad_is_refused_by_the_seam():
    x = torch.ones(1, 1, 4, 4, dtype=torch.complex64, requires_grad=True)
    with pytest.raises(RuntimeError, match="requires grad"):
        nc.call_native("nyquist_ghost", x, 0.5, 1)
