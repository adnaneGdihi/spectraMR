"""The degradation seam: refusals, no-grad, provenance, device dispatch, chain/axis agreement."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spectramr.infrastructure.physics import degrade_seam as seam
from spectramr.infrastructure.physics.degradations import apply_degradation, derive_axis_seed


def _x(shape=(1, 2, 24, 20), seed=0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g) + 1j * torch.randn(shape, generator=g)).to(
        torch.complex64
    ) + 2


@pytest.mark.parametrize("axis", sorted(seam.VOLUME_ONLY_AXES))
def test_volume_only_axes_are_refused_by_name(axis):
    with pytest.raises(seam.UnsupportedDegradationError, match=axis):
        seam.degrade_axis("physics_registry", axis, _x(), 0.5, 1)
    with pytest.raises(seam.UnsupportedDegradationError, match=axis):
        seam.degrade_chain([("t2star_blur", 0.3), (axis, 0.5)], _x(), 1)


def test_a_volume_only_chain_object_cannot_be_built():
    # The chain constructor is the owner of the refusal for a passed DegradationChain.
    with pytest.raises(ValueError, match="inflow_enhancement"):
        seam._chain.DegradationChain([seam._chain.ChainLink("inflow_enhancement", 0.5)])


@pytest.mark.parametrize(
    "x",
    [_x((2, 3, 4, 5, 6)), _x((1, 1, 8, 8)).to(torch.complex128), _x((1, 1, 8, 8)).to("meta")],
    ids=["volume", "dtype", "device"],
)
def test_unsupported_modes_raise_not_fall_back(x):
    with pytest.raises(seam.UnsupportedDegradationError):
        seam.degrade_axis("physics_registry", "gibbs", x, 0.5, 1)


def test_a_tensor_that_requires_grad_is_refused():
    x = _x().real.requires_grad_()
    with pytest.raises(RuntimeError, match="not differentiable"):
        seam.degrade_axis("physics_registry", "gibbs", x, 0.5, 1)
    with pytest.raises(RuntimeError, match="not differentiable"):
        seam.degrade_chain([("t2star_blur", 0.5)], x, 1)


def test_the_output_is_off_graph_and_on_the_input_device():
    out = seam.degrade_axis("physics_registry", "gibbs", _x(), 0.5, 1)
    assert not out.requires_grad and out.device == _x().device and out.dtype == torch.complex64


def test_provenance_stamps_backend_axis_theta_seed_and_rank_rule():
    seam.degrade_axis("physics_registry", "gibbs", _x(), 0.25, 11)
    rec = seam.degrade_provenance()["physics_registry/gibbs"]
    assert (rec["backend"], rec["axis"], rec["theta"], rec["master_seed"]) == (
        "cpu",
        "gibbs",
        0.25,
        11,
    )
    assert isinstance(rec["quantile_rank_rule"], bool)
    seam.degrade_chain([("t2star_blur", 0.1), ("complex_gaussian", 0.4)], _x(), 5)
    chain = seam.degrade_provenance()["chain:t2star_blur,complex_gaussian"]
    assert chain["thetas"] == [0.1, 0.4] and chain["master_seed"] == 5


def test_a_chain_is_the_links_one_at_a_time():
    # DegradationChain seeds each link degrade_into-style, so a compound is bitwise the sequence.
    x, master = _x(), 9
    links = [("t2star_blur", 0.3), ("complex_gaussian", 0.4)]
    step = x
    for axis, theta in links:
        step = seam.degrade_axis("physics_registry", axis, step, theta, master)
    chain = seam.degrade_chain(links, x, master)
    assert torch.equal(chain, step.abs())


def test_cuda_tensors_dispatch_to_the_device_stage_without_a_copy(monkeypatch):
    calls = {}

    class Gpu:
        @staticmethod
        def degrade(source, axis, x, theta, master, **kw):
            calls["axis"] = (source, axis, theta, master, kw["pool"])
            return x

    class GpuChain:
        @staticmethod
        def degrade_chain(pairs, x, master, **kw):
            calls["chain"] = (pairs, master)
            return x.abs()

    import importlib
    import types

    pkg = types.ModuleType("stub_io")
    pkg.__path__ = []
    pkg.gpu, pkg.gpu_chain = Gpu, GpuChain
    lookups = []
    real = importlib.import_module

    def import_module(qualified, *a, **kw):
        if qualified.startswith("stub_io."):
            lookups.append(qualified)
            return {"stub_io.gpu": Gpu, "stub_io.gpu_chain": GpuChain}[qualified]
        return real(qualified, *a, **kw)

    seam._cuda_submodule.cache_clear()
    monkeypatch.setattr(seam, "_backend", lambda x: "cuda")
    monkeypatch.setattr(seam.native_extension, "spectramr_io", pkg)
    monkeypatch.setattr(importlib, "import_module", import_module)
    x = _x()
    assert seam.degrade_axis("physics_registry", "gibbs", x, 0.5, 3, pool="call") is not None
    assert calls["axis"] == ("physics_registry", "gibbs", 0.5, 3, "call")
    seam.degrade_chain([("t2star_blur", 0.5)], x, 3)
    seam.degrade_axis("physics_registry", "gibbs", x, 0.5, 3)
    seam.degrade_chain([("t2star_blur", 0.5)], x, 3)
    assert calls["chain"] == ([("t2star_blur", 0.5)], 3)
    assert sorted(lookups) == ["stub_io.gpu", "stub_io.gpu_chain"]  # each submodule resolved once
    seam._cuda_submodule.cache_clear()
    assert seam.degrade_provenance()["physics_registry/gibbs"]["backend"] == "cuda"


def test_tensor_inputs_reach_the_device_stages_as_host_arrays(monkeypatch):
    seen = []

    class Stage:
        @staticmethod
        def degrade(source, axis, x, theta, master, **kw):
            seen.append(kw["inputs"])
            return x

        @staticmethod
        def degrade_volume(axis, x, theta, master, geometry, **kw):
            seen.append(kw["inputs"])
            return x

        @staticmethod
        def degrade_chain(pairs, x, master, **kw):
            seen.append(kw["inputs"])
            return x.abs()

    monkeypatch.setattr(seam, "_backend", lambda x: "cuda")
    monkeypatch.setattr(seam, "_cuda_submodule", lambda name, symbol: Stage)
    inputs = {"m": torch.arange(6.0).reshape(2, 3).t(), "scalar": [1.0]}
    seam.degrade_axis("physics_registry", "gibbs", _x(), 0.5, 3, inputs=inputs)
    seam.degrade_volume_axis(
        "spin_history", _x((1, 1, 4, 8, 8)), 0.5, 3, _MS_GEOMETRY, inputs=inputs
    )
    seam.degrade_chain([("t2star_blur", 0.5)], _x(), 3, inputs=inputs)
    assert len(seen) == 3
    for got in seen:
        assert isinstance(got["m"], np.ndarray) and got["m"].flags.c_contiguous
        assert got["m"].tolist() == [[0.0, 3.0], [1.0, 4.0], [2.0, 5.0]]
        assert got["scalar"] == [1.0]


def test_complex_gaussian_matches_torch_in_distribution():
    # The fitter's stochastic axis: draws differ per seed, the residual-energy law must agree.
    x, theta, n = _x((1, 1, 32, 32)), 0.6, 80
    py = torch.stack(
        [
            (
                apply_degradation(
                    "complex_gaussian", x, theta, seed=derive_axis_seed(s, "complex_gaussian")
                )
                - x
            )
            .abs()
            .pow(2)
            .sum()
            for s in range(n)
        ]
    )
    rs = torch.stack(
        [
            (seam.degrade_axis("physics_registry", "complex_gaussian", x, theta, s) - x)
            .abs()
            .pow(2)
            .sum()
            for s in range(n)
        ]
    )
    assert float(rs.mean() / py.mean()) == pytest.approx(1.0, abs=0.08)
    assert float(rs.std() / py.std()) == pytest.approx(1.0, abs=0.35)


def test_chain_requirements_are_the_live_native_table():
    table = seam.chain_requirements(["gibbs", "coil_dropout", "field_contrast"])
    assert table == {"coil_dropout": "multicoil", "field_contrast": "qmaps"}


def test_a_chain_missing_a_declared_requirement_fails_at_construction():
    link = seam._chain.ChainLink("coil_dropout", 0.5)
    with pytest.raises(seam._chain.MissingInput, match="multicoil"):
        seam._chain.DegradationChain([link])
    seam._chain.DegradationChain([link], ["multicoil"])


def test_the_native_twin_refuses_real_input():
    with pytest.raises(seam.UnsupportedDegradationError, match="complex64"):
        seam.degrade_twin(_x().real.contiguous(), [("noise", 1.0)], {}, 1)


_MS_GEOMETRY = {"mode": "multislice_2d", "voxel_mm": (5.0, 1.0, 1.0)}


def test_a_volume_axis_runs_on_the_host_and_is_stamped():
    x = _x((1, 2, 6, 24, 20))
    out = seam.degrade_volume_axis("through_plane_pve", x, 0.5, 3, _MS_GEOMETRY)
    assert out.shape == x.shape and out.dtype == x.dtype and not torch.equal(out, x)
    record = seam.degrade_provenance()["physics_registry/through_plane_pve"]
    assert record["backend"] == "cpu" and record["mode"] == "multislice_2d"


@pytest.mark.parametrize(
    "x",
    [_x((1, 2, 24, 20)), _x((1, 1, 4, 8, 8)).to(torch.complex128), _x((1, 1, 4, 8, 8)).to("meta")],
    ids=["slice", "dtype", "device"],
)
def test_a_volume_axis_refuses_what_it_cannot_run(x):
    with pytest.raises(seam.UnsupportedDegradationError):
        seam.degrade_volume_axis("through_plane_pve", x, 0.5, 1, _MS_GEOMETRY)
    with pytest.raises(RuntimeError, match="requires grad"):
        seam.degrade_volume_axis(
            "through_plane_pve", _x((1, 1, 4, 8, 8)).requires_grad_(), 0.5, 1, _MS_GEOMETRY
        )


def test_a_cuda_volume_dispatches_to_the_device_stage(monkeypatch):
    calls = {}

    class GpuVolume:
        @staticmethod
        def degrade_volume(axis, x, theta, master, geometry, **kw):
            calls["volume"] = (axis, theta, master, geometry["mode"])
            return x

    monkeypatch.setattr(seam, "_backend", lambda x: "cuda")
    monkeypatch.setattr(
        seam, "_cuda_submodule", lambda name, symbol: {"gpu_volume": GpuVolume}[name]
    )
    seam.degrade_volume_axis("spin_history", _x((1, 1, 4, 8, 8)), 0.5, 3, _MS_GEOMETRY)
    assert calls["volume"] == ("spin_history", 0.5, 3, "multislice_2d")


def test_an_mps_tensor_is_refused_by_name():
    # The accepted set is read off the device backends, so a third backend type stays refused.
    assert seam.DEVICE_TYPES == ("cpu", "cuda")
    x = torch.empty(1, 1, 8, 8, dtype=torch.complex64, device="meta")
    with pytest.raises(seam.UnsupportedDegradationError, match="'meta' backend"):
        seam._backend(x)


def test_a_cuda_twin_dispatches_to_the_device_twin(monkeypatch):
    calls = []

    class GpuTwin:
        @staticmethod
        def degrade_twin(x, stages, levels, master):
            calls.append((list(stages), dict(levels), master))
            return x

    monkeypatch.setattr(seam, "_backend", lambda x: "cuda")
    monkeypatch.setattr(seam, "_cuda_submodule", lambda name, symbol: {"gpu_twin": GpuTwin}[name])
    seam.degrade_twin(_x(), [("noise", 1.0)], {"a": 1}, 7)
    assert calls == [([("noise", 1.0)], {"a": 1}, 7)]
    assert seam.degrade_provenance()["twin"]["backend"] == "cuda"


def test_a_cpu_twin_stays_on_the_host(monkeypatch):
    monkeypatch.setattr(seam, "_cuda_submodule", lambda *a: pytest.fail("a CPU twin must not reach the device stage"))
    seam.degrade_twin(_x(), [("noise", 1.0)], {}, 7)
    assert seam.degrade_provenance()["twin"]["backend"] == "cpu"


_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@_CUDA
def test_the_cuda_twin_runs_the_device_kernel_without_a_host_sync():
    stages = [("b1", 0.5), ("noise", 1.0)]
    x = _x((2, 1, 32, 24)).cuda()
    seam.degrade_twin(x, stages, {}, 3)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        y = seam.degrade_twin(x, stages, {}, 3)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    ref = seam.degrade_twin(x.cpu(), stages, {}, 3)
    assert y.device == x.device and y.dtype == x.dtype
    scale = float(ref.abs().max())
    assert float((y.cpu() - ref).abs().max()) <= 1e-4 * scale


@_CUDA
def test_a_cuda_twin_with_an_unserved_stage_raises_rather_than_running_on_the_host():
    with pytest.raises(Exception, match="no_such_stage"):
        seam.degrade_twin(_x((1, 1, 16, 16)).cuda(), [("no_such_stage", 1.0)], {}, 1)


def test_the_volume_axes_are_the_wheels_table_and_an_unported_axis_is_refused_by_name():
    ported, unported = seam._native.degrade_volume_table()
    slice_too = frozenset(ported) - seam.VOLUME_ONLY_AXES
    assert frozenset(ported) >= seam.VOLUME_ONLY_AXES
    assert slice_too >= {"complex_gaussian", "emi", "resolution_snr", "rician", "spike"}
    for axis in sorted(slice_too):
        assert seam.degrade_axis("physics_registry", axis, _x(), 0.5, 1).shape == _x().shape
    with pytest.raises(seam.UnsupportedDegradationError, match=unported[0]):
        seam.degrade_volume_axis(unported[0], _x((1, 1, 4, 8, 8)), 0.5, 1, {})
