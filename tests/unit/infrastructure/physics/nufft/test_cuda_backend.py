"""The NUFFT owner's ``cuda`` back end: planted refusals everywhere, parity and no-sync on a GPU."""

from __future__ import annotations

import math
from collections import OrderedDict
from types import SimpleNamespace

import pytest
import torch

from spectramr.core import native_extension
from spectramr.infrastructure.physics.nufft import _cuda_backend
from spectramr.infrastructure.physics.nufft_ops import nufft2, nufft2_adjoint, nufft2_dcf

HW = (24, 20)
NATIVE = getattr(native_extension.spectramr_io, "nufft2d_cuda_init", None) is not None


def _traj(m: int, *lead: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return ((torch.rand(*lead, 2, m, generator=g) * 2 - 1) * math.pi).to(torch.float32)


def _cplx(*shape: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.complex(torch.randn(*shape, generator=g), torch.randn(*shape, generator=g))


@pytest.fixture
def fresh_ext():
    _cuda_backend._ext.cache_clear()
    yield
    _cuda_backend._ext.cache_clear()


def test_cuda_backend_on_cpu_tensors_raises_instead_of_moving_them() -> None:
    with pytest.raises(NotImplementedError, match="no cpu back end"):
        nufft2(_cplx(*HW), _traj(9), norm="none", backend="cuda")
    with pytest.raises(NotImplementedError, match="no cpu back end"):
        nufft2_adjoint(_cplx(9), _traj(9), HW, norm="none", backend="cuda")


def test_tensors_on_two_devices_raise() -> None:
    with pytest.raises(ValueError, match="share one device"):
        nufft2(_cplx(*HW), _traj(9).to("meta"), norm="none")


def test_unknown_backend_raises() -> None:
    with pytest.raises(ValueError, match=r"backend must be one of \['cuda', 'native'\]"):
        nufft2(_cplx(*HW), _traj(9), norm="none", backend="torchkbnufft_gpu")


def test_absent_extension_raises(fresh_ext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native_extension, "spectramr_io", None)
    with pytest.raises(ImportError, match=r"backend='cuda'.*not importable"):
        _cuda_backend._ext()


def test_extension_built_without_cuda_raises(fresh_ext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(native_extension, "spectramr_io", SimpleNamespace(__file__="x.so"))
    with pytest.raises(ImportError, match=r"lacks.*nufft2d_cuda_apply"):
        _cuda_backend._ext()


def test_no_cuda_device_raises(fresh_ext, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = SimpleNamespace(**dict.fromkeys(_cuda_backend._SYMBOLS))
    monkeypatch.setattr(native_extension, "spectramr_io", fake)
    # Patched on the backend, not on torch.cuda: the suite's CUDA-memory fixture reads it later.
    monkeypatch.setattr(_cuda_backend, "_have_device", lambda: False)
    with pytest.raises(RuntimeError, match="needs a CUDA device"):
        _cuda_backend._ext()


def test_two_mapped_copies_of_a_library_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        _cuda_backend, "_mapped", lambda stem: {f"/a/{stem}.so.11", f"/b/{stem}.so.11"}
    )
    with pytest.raises(RuntimeError, match="2 libcufft copies"):
        _cuda_backend._torch_library("nvidia.cufft", "libcufft")


def test_a_missing_torch_library_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_cuda_backend, "_mapped", lambda stem: set())
    with pytest.raises(ImportError, match="needs torch's libnope"):
        _cuda_backend._torch_library("nvidia_no_such_package", "libnope")


def test_density_compensation_is_refused_on_the_device() -> None:
    with pytest.raises(NotImplementedError, match="backend='native'"):
        _cuda_backend.dcf(_traj(9), HW, 3)


@pytest.fixture
def plans(monkeypatch: pytest.MonkeyPatch):
    """The plan cache over a planner that records its calls, on CPU tensors."""
    built = []

    def plan(_ext, traj, h, w):
        built.append((h, w))
        return torch.empty(8, dtype=torch.uint8)

    monkeypatch.setattr(_cuda_backend, "_PLANS", OrderedDict())
    monkeypatch.setattr(_cuda_backend, "_plan", plan)
    monkeypatch.setattr(_cuda_backend, "_stream", lambda t: 0)
    return built


def _get(traj: torch.Tensor, hw: tuple[int, int] = HW) -> torch.Tensor:
    return _cuda_backend._planned(None, traj, *hw)


def test_an_unchanged_trajectory_is_planned_once_through_any_view_of_it(plans) -> None:
    k = _traj(9, 2)
    first = _get(k[1])
    assert _get(k[1]) is first and _get(k.detach()[1]) is first and len(plans) == 1
    assert _get(k[0]) is not first and _get(k[1], (20, 24)) is not first and len(plans) == 3


def test_an_edited_trajectory_is_planned_again(plans) -> None:
    k = _traj(9)
    first = _get(k)
    k.mul_(0.5)
    assert _get(k) is not first
    view = k[:, :4]
    second = _get(k)
    view.zero_()
    assert _get(k) is not second and len(plans) == 3


def test_a_layout_or_stream_of_its_own_gets_its_own_plan(plans, monkeypatch) -> None:
    k = torch.rand(3, 3)
    assert _get(k) is not _get(k.T)
    monkeypatch.setattr(_cuda_backend, "_stream", lambda t: 1)
    _get(k)
    assert len(plans) == 3


def test_an_inference_tensor_is_planned_every_time(plans) -> None:
    with torch.inference_mode():
        k = _traj(9) * 1.0
        _get(k)
        k.zero_()
        _get(k)
    assert len(plans) == 2 and not _cuda_backend._PLANS


def test_the_cache_drops_the_oldest_plan_past_its_bytes(plans, monkeypatch) -> None:
    ks = [_traj(9, seed=i) for i in range(3)]
    held = 8 + ks[0].untyped_storage().nbytes()
    monkeypatch.setattr(_cuda_backend, "_PLANS_MAX_BYTES", 2 * held)
    first = _get(ks[0])
    _get(ks[1])
    assert _get(ks[0]) is first  # now the most recent
    _get(ks[2])
    assert _get(ks[0]) is first and len(plans) == 3
    _get(ks[1])
    assert len(plans) == 4
    monkeypatch.setattr(_cuda_backend, "_PLANS_MAX_BYTES", 1)
    _get(_traj(9, seed=7))
    assert not _cuda_backend._PLANS


# --- GPU ---------------------------------------------------------------------------------------

needs_gpu_build = pytest.mark.skipif(
    not (torch.cuda.is_available() and NATIVE), reason="needs a CUDA device and the cuda wheel"
)


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.cpu().to(torch.complex128), b.to(torch.complex128)
    return float((a - b).abs().max() / b.abs().max())


@needs_gpu_build
@pytest.mark.parametrize("lead", [(), (3,)])
@pytest.mark.parametrize("norm", ["none", "ortho"])
def test_cuda_matches_native(lead, norm) -> None:
    k, x, y = _traj(500, *lead), _cplx(*lead, 2, *HW), _cplx(*lead, 2, 500)
    kd, xd, yd = k.cuda(), x.cuda(), y.cuda()
    ref_f = nufft2(x, k, norm=norm)
    ref_a = nufft2_adjoint(y, k, HW, norm=norm)
    assert _rel(nufft2(xd, kd, norm=norm, backend="cuda"), ref_f) < 1e-5
    assert _rel(nufft2_adjoint(yd, kd, HW, norm=norm, backend="cuda"), ref_a) < 1e-5


@needs_gpu_build
def test_cuda_weighted_adjoint_matches_native() -> None:
    k, y = _traj(400), _cplx(2, 400)
    w = torch.rand(400) + 0.1
    ref = nufft2_adjoint(y, k, HW, norm="ortho", weights=w)
    got = nufft2_adjoint(y.cuda(), k.cuda(), HW, norm="ortho", weights=w.cuda(), backend="cuda")
    assert _rel(got, ref) < 1e-5


@needs_gpu_build
def test_native_on_cuda_tensors_raises() -> None:
    with pytest.raises(NotImplementedError, match="no cuda back end"):
        nufft2(_cplx(*HW).cuda(), _traj(9).cuda(), norm="none")


@needs_gpu_build
def test_cuda_dcf_through_the_owner_raises() -> None:
    with pytest.raises(NotImplementedError, match="no density compensation"):
        nufft2_dcf(_traj(9).cuda(), HW, backend="cuda")


@needs_gpu_build
def test_the_owner_never_syncs_the_host_on_cuda() -> None:
    k, x, y = _traj(300).cuda(), _cplx(2, *HW).cuda(), _cplx(2, 300).cuda()
    nufft2(x, k, norm="ortho", backend="cuda")  # first call compiles and plans outside the check
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        nufft2(x, k, norm="ortho", backend="cuda")
        nufft2_adjoint(y, k, HW, norm="ortho", backend="cuda")
    finally:
        torch.cuda.set_sync_debug_mode("default")


@needs_gpu_build
def test_a_reused_plan_gives_the_same_bytes_and_an_edit_is_seen(monkeypatch) -> None:
    built, real = [], _cuda_backend._plan
    monkeypatch.setattr(_cuda_backend, "_PLANS", OrderedDict())
    monkeypatch.setattr(_cuda_backend, "_plan", lambda *a: built.append(1) or real(*a))
    k, x = _traj(300).cuda(), _cplx(2, *HW).cuda().requires_grad_()
    y = nufft2(x, k, norm="ortho", backend="cuda")
    y.abs().square().sum().backward()
    again = nufft2(x, k, norm="ortho", backend="cuda")
    assert len(built) == 1 and torch.equal(again, y)
    k.mul_(0.5)
    edited = nufft2(x, k, norm="ortho", backend="cuda")
    assert len(built) == 2 and torch.equal(
        edited, nufft2(x, k.clone(), norm="ortho", backend="cuda")
    )


@needs_gpu_build
def test_provenance_names_torch_libraries_and_the_device() -> None:
    p = _cuda_backend.provenance()
    assert p["backend"] == "cuda" and "nvidia" in str(p["cufft"]) and p["device"]
    assert set(p["context"]) == {"current", "primary"}  # nufft2d_cuda_contexts
    assert torch.accelerator.current_device_index() is not None


@needs_gpu_build
def test_the_apply_runs_on_a_torch_allocated_cufft_work_area(monkeypatch) -> None:
    ext = _cuda_backend._ext()
    seen = []
    real = ext.nufft2d_cuda_work_bytes
    monkeypatch.setattr(ext, "nufft2d_cuda_work_bytes", lambda *a: seen.append(a) or real(*a))
    nufft2(_cplx(2, *HW).cuda(), _traj(64).cuda(), norm="none", backend="cuda")
    assert seen and seen[0][1:] == (*HW, 2)


@needs_gpu_build
def test_the_prefix_dcf_of_the_device_matches_the_hosts_to_float_rounding() -> None:
    from spectramr.infrastructure.physics.nufft import dispatch

    k, kept = _traj(400), torch.tensor([400, 250, 40])
    got = dispatch.prefix_dcf("native", k.cuda(), HW, kept, iterations=10)
    ref = dispatch.prefix_dcf("native", k, HW, kept, iterations=10)
    assert got.device.type == "cuda"
    assert torch.allclose(got.cpu(), ref, rtol=1e-3, atol=1e-5)
    assert not bool(got[2, 40:].any())
