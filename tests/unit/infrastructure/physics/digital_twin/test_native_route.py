"""The twin's degradation-only forward on spectramr_io: native vs torch, that it fires through
the provider, and that every call it does not serve says why."""

from __future__ import annotations

import pytest
import torch

import spectramr.infrastructure.physics.digital_twin.forward_pass as forward_pass
from spectramr.infrastructure.physics import degrade_seam
from spectramr.infrastructure.physics.degradations.apply_axis import apply_registry_axis
from spectramr.infrastructure.physics.digital_twin import native_route
from spectramr.infrastructure.physics.digital_twin.levels import _NATIVE_STAGE_FLAGS
from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider
from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

SIZE = (32, 24)
CHAIN = ("b0", "eddy_current", "chemical_shift")


def make_twin(chain=CHAIN, **kw) -> DigitalTwinSimulator:
    flags = dict.fromkeys(_NATIVE_STAGE_FLAGS.values(), False)
    flags.update({_NATIVE_STAGE_FLAGS[s]: True for s in chain})
    return DigitalTwinSimulator(
        im_size=SIZE, marker_type="none", mask_axis="phase", phase_encode_axis=-2, **flags, **kw
    )


def _x() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    c = torch.randn(2, 1, *SIZE, generator=g) + 1j * torch.randn(2, 1, *SIZE, generator=g)
    return (c + 3).to(torch.complex64)


def _torch_only(monkeypatch) -> None:
    monkeypatch.setattr(forward_pass, "native_forward", lambda *a, **k: None)


def _stats(twin, x, n=16):
    rows = []
    for s in range(n):
        y = twin(x, degradation_only=True, seed=s)[0]
        rows.append([float(y.abs().mean()), float((y - x).norm() / x.norm())])
    t = torch.tensor(rows)
    return t.mean(0), t.std(0)


def test_native_matches_torch_in_distribution(monkeypatch):
    x, twin = _x(), make_twin()
    native_mean, native_sd = _stats(twin, x)
    _torch_only(monkeypatch)
    torch_mean, torch_sd = _stats(twin, x)
    se = (native_sd**2 / 16 + torch_sd**2 / 16).sqrt()
    assert abs(native_mean[0] - torch_mean[0]) < 0.06 * torch_mean[0]
    assert abs(native_mean[1] - torch_mean[1]) < 0.10 * torch_mean[1] + 3 * se[1]


def test_the_native_call_has_the_torch_contract_and_is_seeded():
    x, twin = _x(), make_twin()
    y, marker, clean = twin(x, degradation_only=True, seed=3)
    assert y.shape == x.shape and y.dtype == torch.complex64 and not y.requires_grad
    assert marker.shape == (2, 1, *SIZE) and not marker.any() and clean is x
    assert torch.equal(y, twin(x, degradation_only=True, seed=3)[0])
    assert not torch.equal(y, twin(x, degradation_only=True, seed=4)[0])


def test_the_provider_path_fires_the_native_twin(monkeypatch):
    calls = []
    real = native_route.degrade_twin
    monkeypatch.setattr(
        native_route, "degrade_twin", lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    TwinProvider(lambda size: make_twin(), size=SIZE)(_x(), degradation_only=True, seed=1)
    assert calls == [1]
    record = degrade_seam.degrade_provenance()["twin"]
    assert record["route"] == "native" and record["backend"] == "cpu"
    assert record["stages"] == ["b0", "chemical_shift", "eddy_current", "noise"]


def test_a_registry_axis_is_applied_to_the_native_output():
    x = _x()
    twin = make_twin(progressive_degradations=["recon_apodization"])
    y = twin(x, degradation_only=True, seed=3)[0]
    assert degrade_seam.degrade_provenance()["twin"]["route"] == "native"
    native = make_twin()
    native.progressive_degradations = ["recon_apodization"]  # same stage severities, no tail
    base = native(x, degradation_only=True, seed=3)[0]
    want = apply_registry_axis(
        "recon_apodization", base, twin._get_effective_cf("recon_apodization", 1.0), 3
    )
    assert torch.equal(y, want) and not torch.equal(y, base)


def _refused(twin, call, why):
    call(twin)
    record = degrade_seam.degrade_provenance()["twin"]
    assert record["route"] == "torch" and why in record["reason"]


@pytest.mark.parametrize(
    "call, why",
    [
        (lambda t: t(_x(), degradation_only=False, seed=1), "markers"),
        (lambda t: t(_x(), degradation_only=True, snr_target=20.0, seed=1), "snr_target"),
        (lambda t: t(_x().real.contiguous(), degradation_only=True, seed=1), "complex64"),
    ],
    ids=["markers", "snr_target", "real_input"],
)
def test_an_unserved_call_runs_on_torch_and_says_why(call, why):
    _refused(make_twin(), call, why)


@pytest.mark.parametrize(
    "chain, why",
    [(("b0_distortion", "eddy_current"), "last_"), (("undersampling",), "last_")],
)
def test_a_stage_with_side_outputs_stays_on_torch(chain, why):
    kw = {"acceleration": 2.0} if "undersampling" in chain else {}
    _refused(
        make_twin(chain, **kw),
        lambda t: t(_x(), degradation_only=True, seed=1),
        why,
    )


def test_a_plan_refusal_runs_on_torch_with_its_reason():
    twin = make_twin(("motion",), motion_type="periodic")
    _refused(twin, lambda t: t(_x(), degradation_only=True, seed=1), "motion_type")


def test_a_meta_input_is_refused_and_a_host_input_is_served():
    twin, x = make_twin(), _x()
    assert native_route._refusal(twin, x, {}) is None
    assert "cpu and cuda" in native_route._refusal(twin, x.to("meta"), {})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_the_provider_runs_a_cuda_batch_on_the_device_twin():
    degrade_seam._cuda_submodule.cache_clear()
    out = TwinProvider(lambda size: make_twin(), size=SIZE)(
        _x().cuda(), degradation_only=True, seed=1
    )[0]
    record = degrade_seam.degrade_provenance()["twin"]
    assert out.device.type == "cuda" and record["route"] == "native" and record["backend"] == "cuda"
