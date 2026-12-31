"""The receiver of the scanner twin: shared noise, coupled coils and the converter. SIMULATED."""

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.reception", reason="needs a spectramr_io with reception")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_digitiser import DigitiserSchema
from spectramr.data.plane.datasets import _scanner_twin_receiver as receiver
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance
from tests.unit.data.plane.datasets._twin_items import acquired

N = 64
COVARIANCE = [[[1.2, 0.0], [0.3, -0.2]], [[0.3, 0.2], [0.8, 0.0]]]
COUPLING = [[[1.0, 0.0], [0.2, 0.1]], [[0.1, -0.1], [0.9, 0.0]]]
SEEDS = {"patient_class": "brain/healthy", "patient_seed": 3, "item_seed": 5, "coil_seed": 1}
#: One row per path of the noise: the closed form, the sequence engine and the slab.
PATHS: dict[str, tuple[dict, dict]] = {
    "closed": ({"tr_ms": 500, "te_ms": 15}, {}),
    "engine": ({"family": "gradient_echo", "tr_ms": 60, "te_ms": 6, "flip_deg": 30}, {}),
    "slab": (
        {
            "family": "gradient_echo",
            "tr_ms": 60,
            "te_ms": 6,
            "flip_deg": 15,
            "dummies": 800,
            "ideal_spoiling": True,
        },
        {"item": "volume", "volume": {"partitions": 4}},
    ),
}
EVERY_PATH = pytest.mark.parametrize("path", list(PATHS))


def _twin(path: str, coils=None, device="cpu", snr0=6.0, twin=None, **scanner: Any) -> TwinScanner:
    protocol, item = PATHS[path]
    preset = {"snr0": {"brain": snr0}, "acceleration": 1.0, "b0_hz_max": 0.0, "coils": coils or {}}
    config = {
        "matrix": N, "patients": ["brain/healthy"], "n_coils": 2, "protocols": {"p": protocol},
        "protocol_of": {"brain": ["p"]}, "scanners": {"a": preset | scanner}, **item, **(twin or {}),
    }  # fmt: skip
    out = TwinScanner.for_item(
        ScannerTwinConfigSchema.model_validate(config), serves_kspace=path != "slab"
    )
    out.device = torch.device(device)
    return out


def _acquired(path: str, *args: Any, **kw: Any) -> Any:
    return acquired(_twin(path, *args, **kw))


def _covariance(noise: torch.Tensor) -> torch.Tensor:
    noise = noise.flatten(1)
    return noise @ noise.mH / noise.shape[1]


@EVERY_PATH
def test_the_noise_has_the_covariance_and_the_signal_stays(path):
    plain, scan = _acquired(path), _acquired(path, {"noise_covariance": COVARIANCE})
    torch.testing.assert_close(scan.reference, plain.reference, atol=1e-3, rtol=1e-3)
    assert scan.noise_std == plain.noise_std
    found = _covariance(scan.measured - scan.reference) / (2 * scan.noise_std**2)
    want = torch.view_as_complex(torch.tensor(COVARIANCE))
    assert (found - want).abs().max() < 0.06


@EVERY_PATH
def test_coupling_mixes_signal_noise_and_maps_alike(path):
    coils = {"noise_covariance": COVARIANCE, "coil_coupling": COUPLING}
    plain, scan = _acquired(path, {"noise_covariance": COVARIANCE}), _acquired(path, coils)
    c = torch.view_as_complex(torch.tensor(COUPLING))
    want = torch.einsum("ab,b...->a...", c, plain.reference)
    torch.testing.assert_close(scan.reference, want, atol=1e-3, rtol=1e-3)
    psi = c @ torch.view_as_complex(torch.tensor(COVARIANCE)) @ c.mH
    level = psi.diagonal().real.mean()
    assert float(scan.noise_std / plain.noise_std) == pytest.approx(float(level.sqrt()), rel=1e-5)
    found = _covariance(scan.measured - scan.reference) / (2 * plain.noise_std**2)
    assert (found - psi).abs().max() < 0.06
    # The maps served explain the coupled signal: one image of unit coils gives every coil.
    rss = scan.coils.abs().square().sum(0)
    seen = rss > 0
    torch.testing.assert_close(rss[seen], torch.ones_like(rss[seen]), atol=1e-4, rtol=0)


@EVERY_PATH
def test_each_option_of_the_converter_reaches_the_input_alone(path):
    base = _acquired(path, digitiser={"bits": 10})
    gains = [[1.0, 0.0], [0.0, 0.5]]
    for options in (
        {"gain": "per_coil"}, {"coil_gain": gains}, {"cubic": -0.3},
        {"clock_jitter_ps": 200.0, "carrier_mhz": 128.0},
    ):  # fmt: skip
        scan = _acquired(path, digitiser={"bits": 10, **options})
        assert not torch.equal(scan.measured, base.measured), options
        assert torch.equal(scan.reference, base.reference), options
        if "coil_gain" in options:
            want = base.measured * torch.tensor([1.0, 0.5j]).view(
                2, *(1,) * (base.measured.ndim - 1)
            )
            torch.testing.assert_close(scan.measured, want)


def test_the_converter_follows_shared_noise():
    exact = _acquired("engine", {"noise_covariance": COVARIANCE})
    coarse = _acquired("engine", {"noise_covariance": COVARIANCE}, digitiser={"bits": 6})
    gap = (coarse.measured - exact.measured).abs()
    assert 0 < float(gap.max()) < 0.1 * float(exact.measured.abs().max())


def test_the_clock_of_a_scan_is_drawn_from_its_noise_seed():
    row = DigitiserSchema(clock_jitter_ps=1.0, carrier_mhz=128.0)
    seeds = [receiver.for_scan(receiver.converter(row), s).jitter_seed for s in (1, 2, 1)]
    assert seeds[0] == seeds[2] != seeds[1] and 1 not in seeds
    still = receiver.converter(DigitiserSchema())
    assert receiver.for_scan(still, 7) is still and receiver.for_scan(None, 7) is None


def test_the_noise_falls_with_the_exponent_above_3_t():
    one, more = (_acquired("closed", field_t=7.0, snr_exponent=p) for p in (1.0, 2.0))
    assert float(one.noise_std / more.noise_std) == pytest.approx(7 / 3, rel=1e-5)


def test_the_named_covariance_is_the_committed_one_at_mean_one():
    coils = SimpleNamespace(noise_covariance="committed_m4raw", coil_coupling=None)
    rows = np.array(receiver.coil_matrices(coils)["noise_covariance"])
    committed = single_repetition_covariance(dtype=torch.complex128).numpy()
    np.testing.assert_allclose(rows * np.trace(committed).real / 4, committed, rtol=1e-12)
    factor = receiver.noise_factor(coils)
    np.testing.assert_allclose(factor @ factor.conj().T, rows, atol=1e-12)
    assert receiver.noise_level(coils) == 1.0


def test_coils_without_either_matrix_set_nothing():
    coils = SimpleNamespace(noise_covariance=None, coil_coupling=None)
    assert receiver.coil_matrices(coils) == {} and receiver.noise_factor(coils) is None


def test_a_breathing_patient_is_received_by_the_same_coils():
    """The library plays a body that moves for coils that share nothing alone."""
    body = {
        "patients": ["abdomen/healthy"], "protocol_of": {"abdomen": ["p"]}, "physiology": {"levels": 2, "heartbeat": False},
        "scanners": {"a": {"snr0": {"abdomen": 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0}},
    }  # fmt: skip
    seeds = SEEDS | {"patient_class": "abdomen/healthy"}
    items = []
    for coils in ({}, {"coil_coupling": COUPLING}):
        body["scanners"]["a"]["coils"] = coils
        items.append(_twin("engine", twin=body).build("p", preset="a", **seeds))
    plain, coupled = (i["measured_kspace"] * i["scale"] for i in items)
    want = torch.einsum("ab,b...->a...", torch.view_as_complex(torch.tensor(COUPLING)), plain)
    torch.testing.assert_close(coupled, want, atol=1e-3 * float(want.abs().max()), rtol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@EVERY_PATH
def test_the_receiver_runs_on_the_device_of_the_scan(path):
    coils = {"noise_covariance": COVARIANCE, "coil_coupling": COUPLING}
    digitiser = {"bits": 12, "gain": "per_coil", "clock_jitter_ps": 1.0, "carrier_mhz": 128.0}
    host, device = (_acquired(path, coils, d, digitiser=digitiser) for d in ("cpu", "cuda"))
    assert device.measured.is_cuda
    gap = (device.measured.cpu() - host.measured).norm() / host.measured.norm()
    assert gap < 1e-3
