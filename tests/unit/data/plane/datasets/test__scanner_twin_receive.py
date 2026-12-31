"""The receiver's band, interference and echo, and what the scanner's gradients and field do from scan to
scan, in the items of the scanner twin. SIMULATED."""

import importlib
import math
from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.receive_band", reason="needs a spectramr_io with it")
pytest.importorskip("spectramr_io.scanner_session", reason="needs a spectramr_io with it")
pytest.importorskip("spectramr_io.snr_presets", reason="needs a spectramr_io with it")
pytest.importorskip("spectramr_io.sphere_fields", reason="needs a spectramr_io with it")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_receive as receive
from spectramr.data.plane.datasets._scanner_twin_contrasts import acquire_all
from spectramr.data.plane.datasets._scanner_twin_draws import drawn_view
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.infrastructure.physics.fft_ops import ifft2c
from tests.unit.data.plane.datasets._twin_items import acquired, condition_of

N = 32
SE = {"tr_ms": 500, "te_ms": 15}
GRE = {"family": "gradient_echo", "tr_ms": 60, "te_ms": 6, "flip_deg": 30}
#: One row per path of the samples: the closed form, the sequence engine and the slab.
PATHS: dict[str, tuple[dict, dict]] = {
    "closed": (SE, {}),
    "engine": (GRE, {}),
    "slab": (GRE | {"dummies": 200, "ideal_spoiling": True},
             {"item": "volume", "volume": {"partitions": 4}}),
}  # fmt: skip
EVERY_PATH = pytest.mark.parametrize("path", list(PATHS))
TONE = {"frequency_hz": 5000.0, "strength": 3.0}
QUIET = 1e7


def _twin(path: str, device="cpu", snr0=QUIET, protocol=None, twin=None, **scanner: Any) -> Any:
    row, item = PATHS[path]
    level = {} if snr0 is None else {"snr0": {"brain": snr0}}
    preset = level | {"acceleration": 1.0, "b0_hz_max": 0.0} | scanner
    config = {
        "matrix": N, "patients": ["brain/healthy"], "n_coils": 2, "protocols": {"p": row | (protocol or {})},
        "protocol_of": {"brain": ["p"]}, "scanners": {"a": preset}, **item, **(twin or {}),
    }  # fmt: skip
    out = TwinScanner.for_item(ScannerTwinConfigSchema.model_validate(config), serves_kspace=False)
    out.device = torch.device(device)
    return out


def _acquired(path: str, *args: Any, **kw: Any) -> Any:
    return acquired(_twin(path, *args, **kw))


def _peak(kspace: torch.Tensor, axis: int) -> int:
    """The place along ``axis`` of the most signal."""
    energy = kspace.abs().square().movedim(axis, 0).flatten(1).sum(1)
    return int(energy.argmax())


@EVERY_PATH
def test_an_echo_comes_late_in_the_input_alone(path):
    plain, late = _acquired(path), _acquired(path, receive={"echo": {"shift": [5, 0, 0]}})
    assert torch.equal(late.reference, plain.reference) and torch.equal(late.coils, plain.coils)
    assert _peak(late.measured, -1) == _peak(plain.measured, -1) + 5
    assert _peak(late.measured, -2) == _peak(plain.measured, -2)


def test_an_echo_comes_late_along_z_in_a_slab():
    plain, late = _acquired("slab"), _acquired("slab", receive={"echo": {"shift": [0, 0, 1]}})
    assert _peak(late.measured, -3) == _peak(plain.measured, -3) + 1


@pytest.mark.parametrize("protocol", [SE, GRE], ids=["closed", "engine"])
def test_lines_along_the_columns_leave_the_axes_of_the_scanner(protocol):
    turned = {"twin": {"phase_encode_axis": -1}, "protocol": protocol}
    path = "closed" if protocol is SE else "engine"
    plain = _acquired(path, **turned)
    late = _acquired(path, **turned, receive={"echo": {"shift": [5, 0, 0]}})
    assert _peak(late.measured, -1) == _peak(plain.measured, -1) + 5
    long = _acquired(path, **turned, errors={"gradient_scale_error": [0.15, 0, 0]})
    assert _spread(long.measured, -1) > 1.1 * _spread(plain.measured, -1)
    assert _spread(long.measured, -2) == pytest.approx(_spread(plain.measured, -2), rel=0.03)


@EVERY_PATH
def test_a_random_phase_turns_the_whole_scan(path):
    plain, turned = (_acquired(path, receive=r) for r in (None, {"echo": {"random_phase": "scan"}}))
    ratio = torch.vdot(plain.measured.flatten(), turned.measured.flatten())
    turn = ratio / ratio.abs()
    assert abs(math.remainder(float(turn.angle()), 2 * math.pi)) > 1e-3
    gap = (turned.measured - plain.measured * turn).norm() / plain.measured.norm()
    assert gap < 1e-4


def _turn(scan: Any, plain: Any) -> float:
    return float(torch.vdot(plain.measured.flatten(), scan.measured.flatten()).angle())


@EVERY_PATH
@pytest.mark.parametrize(
    "other", [{"echo": {"shift": [3, 0, 0]}}, {"delay": [0.5, 0, 0]}], ids=["shift", "delay"]
)
def test_the_phase_is_applied_once_beside_an_error_that_is_played(path, other):
    errors = {"errors": {"gradient_delay_us": other["delay"]}} if "delay" in other else {}
    shift = other.get("echo", {})
    only = _turn(_acquired(path, receive={"echo": {"random_phase": "scan"}}), _acquired(path))
    plain = _acquired(path, **errors, **({"receive": {"echo": shift}} if shift else {}))
    both = _acquired(path, **errors, receive={"echo": shift | {"random_phase": "scan"}})
    assert math.remainder(_turn(both, plain) - only, 2 * math.pi) == pytest.approx(0, abs=1e-4)
    assert not torch.allclose(plain.measured, _acquired(path).measured)


@pytest.mark.parametrize(
    ("path", "module", "name"),
    [
        ("engine", "_scanner_twin_play", "play_clean"),
        ("slab", "_scanner_twin_volume_scan", "with_physics"),
    ],
)
def test_a_random_phase_alone_replays_nothing(path, module, name, monkeypatch):
    held = importlib.import_module(f"spectramr.data.plane.datasets.{module}")
    plays, play = [], getattr(held, name)
    monkeypatch.setattr(held, name, lambda *a, **k: (plays.append(1), play(*a, **k))[1])
    counts = []
    for row in (None, {"echo": {"random_phase": "repeat"}}):
        plays.clear()
        _acquired(path, receive=row, protocol={"averages": 3})
        counts.append(len(plays))
    assert counts[0] == counts[1] > 0


@EVERY_PATH
def test_a_tone_has_its_strength_over_the_noise(path):
    plain = _acquired(path, snr0=6.0)
    loud = _acquired(path, snr0=6.0, receive={"interference": {"lines": [TONE]}})
    assert torch.equal(loud.reference, plain.reference) and loud.noise_std == plain.noise_std
    size = (loud.measured - plain.measured).abs().square().mean().sqrt()
    assert float(size / (plain.noise_std * math.sqrt(2))) == pytest.approx(3.0, rel=1e-3)


def test_spikes_fall_in_few_samples():
    row = {"spikes": {"per_second": 100.0, "strength": 50.0}}
    plain, hit = (_acquired("closed", snr0=6.0, receive=r) for r in (None, {"interference": row}))
    share = ((hit.measured - plain.measured).abs() > 1e-3 * hit.noise_std).float().mean()
    assert 0 < share < 0.05


@EVERY_PATH
def test_a_narrow_filter_correlates_the_noise_and_leaves_the_signal(path):
    def noise(**kw):
        scan = _acquired(path, snr0=6.0, **kw)
        return scan.measured - scan.reference, scan

    white, plain = noise()
    band, scan = noise(receive={"band": {"filter_hz": 1.5e4}})
    assert torch.equal(scan.reference, plain.reference)

    def neighbours(v):
        return float((v[..., 1:] * v[..., :-1].conj()).mean().real / v.abs().square().mean())

    assert neighbours(band) > 0.5 > 0.15 > abs(neighbours(white))
    assert float(band.norm() / white.norm()) == pytest.approx(1.0, abs=0.15)


def test_a_band_on_the_signal_shades_the_image_along_the_readout():
    row = {"filter_hz": 2.5e4, "filter_order": 2}
    noise_only, both = (
        _acquired("closed", receive={"band": row | {"signal": s}}) for s in (False, True)
    )
    plain, shaded = (ifft2c(s.measured).abs().square().sum(0) for s in (noise_only, both))
    gain = (shaded.sum(-2) / plain.sum(-2).clamp_min(1e-12))[8:24]
    assert gain[0] < gain[8] and gain[-1] < gain[8]


def _spread(kspace: torch.Tensor, axis: int) -> float:
    """The width of the image along ``axis``."""
    image = ifft2c(kspace).abs().square().movedim(axis, 0).flatten(1).sum(1).double()
    at = torch.arange(len(image), dtype=torch.float64)
    centre = (at * image).sum() / image.sum()
    return float(((at - centre).square() * image).sum() / image.sum()) ** 0.5


@EVERY_PATH
def test_stronger_gradients_stretch_the_input_along_their_axis(path):
    plain = _acquired(path)
    long = _acquired(path, errors={"gradient_scale_error": [0.15, 0, 0]})
    torch.testing.assert_close(long.reference, plain.reference, rtol=1e-4, atol=1e-3)
    want = _spread(plain.measured, -1) * 1.15
    assert _spread(long.measured, -1) == pytest.approx(want, rel=0.04)
    assert _spread(long.measured, -2) == pytest.approx(_spread(plain.measured, -2), rel=0.03)


def test_a_drift_turns_the_lines_of_a_slice():
    plain = _acquired("closed")
    row = {"line_terms": {"field_drift": {"hz_per_s": 2.0}}}
    drift = _acquired("closed", errors=row)
    torch.testing.assert_close(drift.reference, plain.reference, rtol=1e-4, atol=1e-3)
    change = (drift.measured - plain.measured).norm() / plain.measured.norm()
    assert 1e-3 < change < 1.0
    still = _acquired("closed", errors={"line_terms": {"field_drift": {"hz_per_s": 1e-9}}})
    torch.testing.assert_close(still.measured, plain.measured, rtol=1e-3, atol=1e-2)


@pytest.mark.parametrize("path", ["closed", "engine"])
def test_each_average_has_its_own_interference_and_echo_phase(path):
    def size(**row):
        twice = {"protocol": {"averages": 4}, "snr0": 6.0}
        plain, scan = _acquired(path, **twice), _acquired(path, **twice, receive=row)
        return float((scan.measured - plain.measured).norm()), scan, plain

    one = {"protocol": {"averages": 1}, "snr0": 6.0}
    single = _acquired(path, **one, receive={"interference": {"lines": [TONE]}})
    alone = float((single.measured - _acquired(path, **one).measured).norm())
    # The phases differ, so four tones do not add up to one.
    assert size(interference={"lines": [TONE]})[0] < 0.95 * alone
    _, spread, plain = size(echo={"random_phase": "repeat"})
    _, turned, _ = size(echo={"random_phase": "scan"})
    assert spread.measured.norm() < 0.95 * plain.measured.norm()
    assert float(turned.measured.norm()) == pytest.approx(float(plain.measured.norm()), rel=0.02)


def test_a_session_drifts_from_its_first_scan_on():
    twin = {"item": "session", "protocols": {"p": SE, "q": SE | {"te_ms": 60}},
            "protocol_of": {"brain": ["p", "q"]}}  # fmt: skip
    row = {"ppm_per_hour": 20.0, "gain_per_hour": [0.6, 0, 0], "minutes_apart": 10.0}

    def scans(**scanner):
        made = _twin("closed", twin=twin, **scanner)
        maps = made.render("brain/healthy", 3, None, "a")
        gen, plays = made.plays("brain", "session", "a", 5)
        condition = made.condition(gen, maps, "a", "brain", 1)
        return acquire_all(made, "brain", maps, condition, plays)

    plain, drifted = scans(), scans(session_drift=row)
    torch.testing.assert_close(drifted[0].measured, plain[0].measured)
    for a, b in zip(plain, drifted, strict=True):
        assert torch.equal(a.reference, b.reference)
    want = _spread(plain[1].measured, -1) * 1.1
    assert _spread(drifted[1].measured, -1) == pytest.approx(want, rel=0.04)
    walk = {"gain_walk": [0.2, 0, 0], "minutes_apart": 10.0, "start_minutes": 60.0}
    first, again = scans(session_drift=walk), scans(session_drift=walk)
    assert torch.equal(first[0].measured, again[0].measured)
    assert not torch.equal(first[0].measured, plain[0].measured)


def test_a_named_noise_level_reaches_the_scan_and_the_provenance():
    scan = _acquired("closed", snr0=4.4, snr0_field_t=0.3, field_t=0.3)
    named = _twin("closed", snr0=None, field_t=0.3, snr_preset="permanent_0t3_head")
    assert torch.equal(acquired(named).measured, scan.measured)
    facts = receive.receiver_facts(named.config)["snr_presets"]["a"]
    assert facts["name"] == "permanent_0t3_head" and facts["status"] == "derived"
    assert receive.receiver_facts(_twin("closed").config) == {}


def test_each_item_draws_its_receiver_and_no_other_draw_moves():
    row = {
        "receive": {
            "band": {"coil_q": 50},
            "interference": {"lines": [TONE], "mains": {"centre_hz": 0, "strength": 1.0}},
            "echo": {"shift": [4, 0, 0]},
        },
        "errors": {"gradient_scale_error": [0.02, 0, 0]},
    }
    old = {"snr0_factor": [0.5, 2.0], "b0_hz_max": [0.0, 9.0]}
    new = {
        "coil_q": [20, 60], "interference_factor": [0, 2], "interference_shift_hz": [-100, 100],
        "echo_shift_factor": [-1, 1], "gradient_scale_factor": [-1, 1],
    }  # fmt: skip
    views = []
    for draw in (old, old | new):
        twin = _twin("closed", draw=draw, **row)
        views.append(drawn_view(twin, "brain/healthy", "a", 7, 1))
    plain, drawn = (record["scanner"] for _, record in views)
    assert {k: drawn[k] for k in plain} == plain and set(drawn) - set(plain) == set(new)
    for name in new:  # each has a seed of its own name: a range beside it moves it neither
        alone = _twin("closed", draw={name: new[name]}, **row)
        assert drawn_view(alone, "brain/healthy", "a", 7, 1)[1]["scanner"] == {name: drawn[name]}
    preset = views[1][0].config.scanners["a"]
    assert preset.receive.band.coil_q == drawn["coil_q"]
    tone = preset.receive.interference.lines[0]
    assert tone.strength == pytest.approx(3.0 * drawn["interference_factor"])
    assert tone.frequency_hz == pytest.approx(5000 + drawn["interference_shift_hz"])
    assert preset.receive.interference.mains.centre_hz == drawn["interference_shift_hz"]
    assert preset.receive.echo.shift[0] == pytest.approx(4 * drawn["echo_shift_factor"])
    scale = preset.errors.gradient_scale_error[0]
    assert scale == pytest.approx(0.02 * drawn["gradient_scale_factor"])


def test_a_sphere_sets_the_receive_and_the_transmit_field():
    ball = {"body": "sphere", "head_radius_mm": 100, "array_radius_mm": 140, "loop_radius_mm": 50}
    twin = _twin("closed", coils={"kind": "dielectric", "dielectric": ball}, b1_range=(1.0, 1.0))
    maps, condition = condition_of(twin)
    scanner = condition.scanner
    assert scanner.coil_maps.shape[0] == 2
    middle = maps.pd.shape[-1] // 2
    b1 = scanner.b1_scale
    # Water at 3 T: the transmit field is strongest in the middle.
    assert float(b1[middle, middle]) == pytest.approx(1.0, abs=0.01) and float(b1.min()) < 0.9


EVERYTHING = {
    "receive": {
        "band": {"coil_q": 50, "filter_hz": 3e4, "signal": True},
        "interference": {"lines": [TONE], "spikes": {"per_second": 50.0, "strength": 20.0}},
        "echo": {"shift": [3, 1, 0], "random_phase": "scan"},
    },
    "errors": {"gradient_scale_error": [0.02, -0.01, 0.0]},
}


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@EVERY_PATH
def test_all_of_it_runs_on_the_device_of_the_scan(path):
    host, device = (_acquired(path, d, 6.0, **EVERYTHING) for d in ("cpu", "cuda"))
    assert device.measured.is_cuda
    gap = (device.measured.cpu() - host.measured).norm() / host.measured.norm()
    assert gap < 1e-3
