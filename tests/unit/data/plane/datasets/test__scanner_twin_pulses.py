"""``protocols.*.pulses``: pulses played from their samples. SIMULATED."""

import numpy as np
import pytest
import torch

pytest.importorskip("spectramr_io.full_pulses", reason="needs a spectramr_io with full pulses")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_coil_maps import solver_files
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.infrastructure.physics.fft_ops import ifft2c

GRE = {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20, "ideal_spoiling": True}
SE = {"family": "spin_echo", "tr_ms": 500, "te_ms": 20, "min_amplitude": 0.01}
FEW = {"slice_bins": 9}


def _twin(protocol, scanner=None, device="cpu", field_t=0.3, **twin):
    preset = {"snr0": {"brain": 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": (1.0, 1.0)}
    config = ScannerTwinConfigSchema(
        matrix=32, field_t=field_t, patients=["brain/healthy"], protocols={"p": protocol},
        protocol_of={"brain": ["p"]}, scanners={"a": preset | (scanner or {})}, **twin,
    )  # fmt: skip
    found = TwinScanner.for_item(config, serves_kspace=False)
    found.device = torch.device(device)
    return found


def _scan(twin, seed=5):
    maps = twin.render("brain/healthy", 3, None, "a")
    gen, [(_, noise, lines)] = twin.plays("brain", "p", "a", seed)
    condition = twin.condition(gen, maps, "a", "brain", 1)
    return twin.acquire("brain", "p", maps, condition, lines, noise)


def _image(kspace):
    return ifft2c(kspace).abs().square().sum(0).sqrt()


def _off(a, b):
    return float((a - b).norm() / b.norm())


@pytest.fixture(scope="module")
def hard():
    return _image(_scan(_twin(GRE)).measured)


@pytest.fixture(scope="module")
def full():
    return _image(_scan(_twin(GRE | {"pulses": FEW})).measured)


def test_full_pulses_scale_the_signal_by_their_slice_profile(hard, full):
    ratio = float(full.norm() / hard.norm())
    assert 0.6 < ratio < 1.3 and _off(full, hard) > 0.005
    assert _off(full / ratio, hard) < 0.1


def test_a_spin_echo_with_pulses_is_played_by_the_engine():
    twin = _twin(SE | {"pulses": FEW})
    assert not twin.config.protocols["p"].closed_form
    row = {k: v for k, v in SE.items() if k != "min_amplitude"}
    assert _off(_image(_scan(twin).measured), _image(_scan(_twin(row)).measured)) > 0.005


def test_an_offset_slice_is_excited_where_the_scanner_lies(full):
    moved = _twin(GRE | {"pulses": FEW | {"slice_offset_mm": 10.0}}, {"offset_mm": 10.0})
    scan = _scan(moved)
    assert _image(scan.measured).norm() > 0.5 * full.norm()
    assert "slice_offset_mm" not in str(
        _twin(GRE | {"pulses": FEW}).config.protocols["p"].options()
    )


@pytest.mark.parametrize(
    "design",
    [{"tbw": 6.0}, {"tbw": 6.0, "phase": "minimum"}],
    ids=["linear", "minimum"],
)
def test_a_designed_excitation_is_the_pulse_of_the_file(full, design):
    twin = _twin(GRE | {"pulses": FEW | {"excitation": design}})
    assert (
        twin.full_sequence("brain", "p", 5.0)[0] != _twin(GRE).full_sequence("brain", "p", 5.0)[0]
    )
    assert _off(_image(_scan(twin).measured), full) > 0.005


def test_an_adiabatic_inversion_withstands_a_low_b1():
    ir = {
        "family": "inversion_recovery",
        "tr_ms": 1500,
        "te_ms": 20,
        "ti_ms": 300,
        "pulse_ms": 6.0,
        "min_amplitude": 0.02,
    }
    sech = {"design": "adiabatic", "bandwidth_hz": 1500.0, "peak_hz": 1200.0}
    images = {}
    for name, block in {"sinc": {}, "sech": {"inversion": sech}}.items():
        for b1 in (1.0, 0.8):
            pulses = FEW | {"relaxation_bound": 0.5} | block
            scan = _scan(_twin(ir | {"pulses": pulses}, {"b1_range": (b1, b1)}))
            images[name, b1] = _image(scan.measured)
    lost = {n: _off(images[n, 0.8], images[n, 1.0]) for n in ("sinc", "sech")}
    assert lost["sech"] < lost["sinc"]


def test_a_pulse_that_the_family_does_not_play_is_refused():
    with pytest.raises(ValueError, match=r"protocols\.p of a brain.*refocusing"):
        _twin(GRE | {"pulses": {"refocusing": {"tbw": 4.0}}})


def _array(tmp_path, field_t=0.3):
    axis = np.linspace(-200, 200, 21)
    _, _, x = np.meshgrid(axis, axis, axis, indexing="ij")
    maps = np.stack([1 + x / 400, 1 - x / 400]) + 0j
    path = tmp_path / "tx.npz"
    np.savez(path, frequency_mhz=42.577 * field_t, x_mm=axis, y_mm=axis, z_mm=axis, b1_minus=maps)
    return str(path)


def test_the_weights_of_a_transmit_array_shape_the_flip_angle(tmp_path):
    file = _array(tmp_path)
    images = {}
    for name, weights in {"both": [(0.7, 0), (0.7, 0)], "first": [(1, 0), (0, 0)]}.items():
        twin = _twin(GRE | {"pulses": FEW | {"transmit": {"file": file, "weights": weights}}})
        images[name] = _image(_scan(twin).measured)
    ratio = images["first"] / images["both"].clamp_min(images["both"].max() * 0.1)
    inside = images["both"] > 0.3 * images["both"].max()
    left, right = (ratio[:, s][inside[:, s]].mean() for s in (slice(0, 16), slice(16, 32)))
    assert right > 1.1 * left
    assert set(solver_files(twin.config)) == {"protocols.p"}


def test_the_transmit_file_must_be_of_the_field(tmp_path):
    file = _array(tmp_path, field_t=1.5)
    twin = _twin(GRE | {"pulses": FEW | {"transmit": {"file": file, "weights": [(1, 0), (1, 0)]}}})
    with pytest.raises(ValueError, match="MHz"):
        _scan(twin)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_plays_the_same_pulses(full):
    got = _image(_scan(_twin(GRE | {"pulses": FEW}, device="cuda")).measured).cpu()
    assert _off(got, full) < 1e-3


def test_an_ideal_target_has_a_uniform_transmit_field_beside_an_array(tmp_path):
    array = {"transmit": {"file": _array(tmp_path), "weights": [(1, 0), (0, 0)]}}
    seen = {}
    for name, target in (("ideal", {"target_scanner": "ideal"}), ("same", {})):
        for how, pulses in (("array", FEW | array), ("one", FEW)):
            twin = _twin(GRE | {"pulses": pulses}, scanner=target)
            seen[name, how] = _image(_scan(twin).reference)
    assert torch.equal(seen["ideal", "array"], seen["ideal", "one"])
    assert _off(seen["same", "array"], seen["same", "one"]) > 0.05
