"""The further sequence families: what an item of each is. SIMULATED."""

import numpy as np
import pytest
import torch

pytest.importorskip(
    "spectramr_io.sequence_sampling", reason="needs a spectramr_io with the further families"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.infrastructure.physics.fft_ops import ifft2c

SPOILED = {"ideal_spoiling": True}
GRE = SPOILED | {"family": "gradient_echo", "tr_ms": 100, "te_ms": 8, "flip_deg": 20}
FEW = {"pulses": {"slice_bins": 9}}
DIXON = SPOILED | {
    "family": "dixon",
    "tr_ms": 100,
    "flip_deg": 20,
    "sequence": {"te_ms": [11.5, 23]},
}
FRAMES = SPOILED | {
    "family": "fingerprinting", "tr_ms": 25, "te_ms": 4, "interleaves": 8,
    "sequence": {"flip_deg": [10, 20, 30, 40, 50], "shots": 8, "recovery_ms": 1000, "ti_ms": 20},
}  # fmt: skip
MP2RAGE = SPOILED | {
    "family": "mp2rage", "tr_ms": 4000, "te_ms": 4,
    "sequence": {"echo_spacing_ms": 10, "ti_ms": [700, 2500], "flip_deg": [4, 5]},
}  # fmt: skip
GADOLINIUM = SPOILED | {
    "family": "late_gadolinium", "te_ms": 4, "flip_deg": 15,
    "sequence": {"rr_ms": 900, "trigger_delay_ms": 600, "segments": 8, "echo_spacing_ms": 10,
                 "reference_flip_deg": 5, "ti_ms": 300},
}  # fmt: skip
MOLLI = {
    "family": "molli", "tr_ms": 6, "flip_deg": 35, "dwell_us": 10, "min_amplitude": 0.01,
    "sequence": {"rr_ms": 900, "trigger_delay_ms": 600, "ti_ms": [140, 220]},
}  # fmt: skip
#: Protocol, and TR, TE, TI and flip angle of its image.
FAMILIES = {
    "mprage": (
        SPOILED | {"tr_ms": 2000, "ti_ms": 900, "te_ms": 4, "flip_deg": 8, "family": "mprage",
                   "sequence": {"echo_spacing_ms": 10}},
        (2000, 4, 900, 8),
    ),
    "mp2rage": (MP2RAGE | {"image": 1}, (4000, 4, 2500, 5)),
    "dixon": (DIXON | {"image": 1}, (100, 23, 0, 20)),
    "fingerprinting": (FRAMES | {"image": 3}, (25, 4.01, 95, 40)),
    "late_gadolinium": (GADOLINIUM | {"image": 1}, (10, 4, 1200, 5)),
    "molli": (MOLLI | {"image": 2}, (6, 3, 1940, 35)),
    "steam": (
        {"family": "steam", "tr_ms": 1500, "te_ms": 50, "min_amplitude": 0.02,
         "sequence": {"tm_ms": 100}},
        (1500, 150, 0, 90),
    ),
    "diffusion_echo_planar": (
        {"family": "diffusion_echo_planar", "te_ms": 120, "dwell_us": 10},
        (135.69, 120, 0, 90),
    ),
    "zero_echo": (
        SPOILED | {"family": "zero_echo", "tr_ms": 10, "flip_deg": 4, "dwell_us": 50,
                   "sequence": {"pulse_us": 10}}, (10, 0.03, 0, 4),
    ),
    "ultrashort_echo": (
        SPOILED | FEW | {"family": "ultrashort_echo", "tr_ms": 20, "flip_deg": 15, "dwell_us": 10,
                         "sequence": {"te_us": 100}},
        (20, 0.105, 0, 15),
    ),
}  # fmt: skip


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
    return maps, twin.acquire("brain", "p", maps, condition, lines, noise)


def _image(kspace):
    return ifft2c(kspace).abs().square().sum(0).sqrt()


def _off(a, b):
    return float((a - b).norm() / b.norm())


def _level(protocol, tissue, **kw):
    """The mean over ``tissue`` of the target."""
    maps, scan = _scan(_twin(protocol, **kw))
    pd = torch.nn.functional.avg_pool2d((maps.pd > 0).float()[None], maps.oversample)[0]
    t1 = torch.nn.functional.avg_pool2d(maps.t1_ms[None], maps.oversample)[0]
    inside = (pd == 1) & ((t1 > 1500) if tissue == "fluid" else (t1 < 700))
    return float(_image(scan.reference)[inside].mean())


@pytest.mark.parametrize("name", FAMILIES)
def test_an_item_is_one_image_with_its_own_timing(name):
    protocol, want = FAMILIES[name]
    maps, scan = _scan(_twin(protocol))
    timing = scan.timing
    got = (timing.tr_ms, timing.te_ms, timing.ti_ms, timing.flip_deg)
    assert got == pytest.approx(want, abs=10 if name == "molli" else 0.02)
    assert _off(_image(scan.measured), _image(scan.reference)) < 1e-3
    # The image is that of the head: bright inside and dark outside.
    head = torch.nn.functional.avg_pool2d((maps.pd > 0).float()[None], maps.oversample)[0]
    image = _image(scan.reference)
    assert image[head == 1].mean() > 5 * image[head == 0].mean()


def test_the_images_of_a_scan_differ_as_their_times_do():
    early, late = (_level(MOLLI | {"image": i}, "white") for i in (0, 4))
    assert late > 1.1 * early
    against, along = (_image(_scan(_twin(DIXON | {"image": i}))[1].reference) for i in (0, 1))
    assert _off(against, along) > 0.05


def test_diffusion_weighting_takes_the_signal_of_fluid():
    plain, _ = FAMILIES["diffusion_echo_planar"]
    for row in (plain, FAMILIES["steam"][0]):
        weighted = row | {"b_value": 800}
        more = {"sequence": row.get("sequence", {}) | {"b_direction": [1, 1, 0]}}
        assert _level(weighted | more, "fluid") < 0.4 * _level(row, "fluid")


def test_an_image_that_is_not_read_is_refused():
    with pytest.raises(ValueError, match="reads 2 here"):
        _twin(DIXON | {"image": 2}).full_sequence("brain", "p", 5.0)


def test_a_missing_option_is_refused_by_name():
    with pytest.raises(ValueError, match=r"protocols\.p.*tm_ms"):
        _twin({"family": "steam", "tr_ms": 900, "te_ms": 50}).full_sequence("brain", "p", 5.0)


def test_a_late_first_sample_leaves_no_centre():
    late = FAMILIES["zero_echo"][0] | {"dwell_us": 10, "sequence": {"switch_us": 20}}
    with pytest.raises(ValueError, match="misses the centre"):
        _twin(late).full_sequence("brain", "p", 5.0)


def test_options_that_thin_a_sequence_leave_the_target_whole():
    thin = GRE | {"sequence": {"partial_fourier": 0.75, "acceleration": 2, "acs_lines": 8}}
    _, scan = _scan(_twin(thin))
    _, whole = _scan(_twin(GRE))
    rows = scan.mask[0, :, 0] > 0
    assert rows.sum() < 20 and not rows[:8].any() and rows[12:20].all()
    torch.testing.assert_close(scan.reference, whole.reference)
    assert not scan.measured[:, ~rows].any()


def test_a_spiral_can_be_thin_at_its_edge():
    spiral = SPOILED | {
        "family": "spiral",
        "tr_ms": 50,
        "te_ms": 5,
        "flip_deg": 20,
        "interleaves": 8,
    }
    _, scan = _scan(_twin(spiral | {"sequence": {"edge_undersampling": 3.0}}))
    _, whole = _scan(_twin(spiral))
    assert scan.mask.sum() < 0.8 * whole.mask.sum()
    torch.testing.assert_close(scan.reference, whole.reference)


def test_the_label_is_that_of_the_blood_of_the_patient():
    """Played label pulses leave the slice alone: the pair differs as one of a plain echo-planar scan."""
    timing = {"te_ms": 40, "dwell_us": 10, "asl_label_s": 0.04, "asl_delay_s": 0.5}
    played = FEW | timing | {"family": "pseudo_continuous_labelling"}
    plain = FEW | timing | {"family": "echo_planar", "tr_ms": 3000, "dummies": 0}
    lost = []
    for row in (played, plain):
        control, label = (
            _image(_scan(_twin(row | {"asl": side}, field_t=3.0))[1].reference)
            for side in ("control", "label")
        )
        lost.append((control - label) / control.max())
    assert lost[1].max() > 1e-4 and _off(lost[0], lost[1]) < 0.1


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", ["mp2rage", "fingerprinting", "ultrashort_echo"])
def test_cuda_serves_the_same_image(name):
    protocol, _ = FAMILIES[name]
    want, got = (_scan(_twin(protocol, device=d))[1].reference.cpu() for d in ("cpu", "cuda"))
    assert _off(got, want) < 1e-3


def test_the_rows_of_an_image_are_numbered_from_zero():
    code = _twin(DIXON | {"image": 1}).encoded("brain", "p", 5.0, 32)[1]
    assert np.array_equal(np.unique(code.readout), np.arange(32)) and code.readouts == 32
