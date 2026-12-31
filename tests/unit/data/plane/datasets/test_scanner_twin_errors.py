"""Scanner errors, fat suppression and dielectric coils through the route's items. SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.scanner_errors", reason="needs a spectramr_io with the errors")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

N = 32
PROTOCOLS = {
    "t1w": {"tr_ms": 600, "te_ms": 20},
    "gre": {"family": "gradient_echo", "tr_ms": 100, "te_ms": 6, "flip_deg": 40},
}
QUIET = {"snr0": {"brain": 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": (1, 1)}
INPUT_ERRORS = {
    "delay": {"gradient_delay_us": (8.0, 8.0, 0.0)},
    "eddy": {"eddy": [(0.02, 5.0)]},
    "motion": {"motion": {"kind": "step", "translation_mm": 20.0, "rotation_deg": 5.0}},
}
MAPS = ("t1", "t2", "adc", "map_mask", "lesion_mask")


def _session(preset, protocols=PROTOCOLS, **seeds):
    config = ScannerTwinConfigSchema(
        matrix=N,
        patients=["brain/tumour"],
        protocols=protocols,
        protocol_of={"brain": list(protocols)},
        scanners={"a": preset},
        item="session",
    )
    given = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1} | seeds
    return TwinScanner(config, serves_kspace=False).build(
        "session", preset="a", patient_class="brain/tumour", **given
    )


def _images(item, key):
    return item[key] * item["scale"]


def _maps(item):
    found = {k: item.get(k, item.get(f"{k}_ms")) for k in MAPS}
    assert all(v is not None for v in found.values()), sorted(item)
    return found | {"pd": item["pd"] * item["scale"]}


@pytest.fixture(scope="module")
def ideal():
    return _session(QUIET)


@pytest.mark.parametrize("name", INPUT_ERRORS)
def test_an_input_error_changes_the_input_and_no_target(ideal, name):
    item = _session(QUIET | {"errors": INPUT_ERRORS[name]})
    want, got = _maps(ideal), _maps(item)
    for key in want:
        torch.testing.assert_close(got[key], want[key], rtol=1e-5, atol=1e-6, msg=key)
    a, b = _images(item, "target"), _images(ideal, "target")
    torch.testing.assert_close(a[1], b[1], rtol=1e-4, atol=1e-5)  # the gradient echo: one engine
    # The spin echo is played now: the engine keeps the coherence CSF still has after a TR.
    assert (a[0] - b[0]).norm() < 0.02 * b[0].norm()
    off = [(x - y).norm() / y.norm() for x, y in zip(_images(item, "input"), a, strict=True)]
    # A delay of 0.4 samples shifts every line alike: a phase ramp, all but gone in the magnitude.
    assert min(off) > (1e-4 if name == "delay" else 0.03)


def test_the_slice_profile_is_in_both_images_and_not_in_the_maps(ideal):
    item = _session(QUIET | {"errors": {"slice_profile": "bloch"}})
    for key, want in _maps(ideal).items():
        torch.testing.assert_close(_maps(item)[key], want, rtol=1e-5, atol=1e-6, msg=key)
    a, b = _images(item, "input"), _images(item, "target")
    assert (a - b).norm() < 1e-3 * b.norm()
    assert (b - _images(ideal, "target")).norm() > 0.05 * b.norm()


def test_an_error_block_without_an_error_changes_no_bit():
    noisy = {"snr0": {"brain": 12.0}, "digitiser": {"bits": 12}}
    plain, empty = _session(noisy), _session(noisy | {"errors": {}})
    assert plain.keys() == empty.keys()
    for key, value in plain.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, empty[key]), key
        else:
            assert value == empty[key], key


def test_motion_is_drawn_from_the_items_seed():
    preset = QUIET | {"errors": {"motion": {"kind": "jitter", "translation_mm": 3.0}}}
    a, again, other = (_session(preset, item_seed=s) for s in (5, 5, 6))
    assert torch.equal(a["input"], again["input"])
    torch.testing.assert_close(_images(a, "target"), _images(other, "target"))
    change = _images(a, "input") - _images(other, "input")
    assert change.norm() > 0.05 * _images(a, "input").norm()


@pytest.mark.parametrize("engine", ["scan", "play"])
def test_fat_suppression_darkens_the_scalp_of_a_diffusion_scan_and_leaves_the_brain(engine):
    row = {"tr_ms": 4000, "te_ms": 90, "b_value": 1000, "min_amplitude": 0.01}
    protocols = {"dwi": row, "dwi_fs": row | {"fat_suppression": 0.95}}
    preset = QUIET | {"concomitant": True}
    if engine == "scan":
        preset, protocols = (
            QUIET,
            {k: {o: v for o, v in p.items() if o != "min_amplitude"} for k, p in protocols.items()},
        )
    item = _session(preset, protocols)
    tissue = item["map_mask"][0]
    for key in ("input", "target"):
        bright, dark = _images(item, key)
        scalp = (tissue == 0) & (bright > 0.2 * bright.max())
        assert scalp.sum() > N
        assert dark[scalp].mean() < 0.2 * bright[scalp].mean()
        brain = tissue > 0.99
        assert ((dark - bright).abs() / bright)[brain].median() < 0.1


@pytest.mark.parametrize("field_t", [3.0, 7.0])
def test_dielectric_coils_serve_consistent_items_above_the_quasi_static_limit(field_t):
    preset = QUIET | {"field_t": field_t}
    item = _session(preset | {"coils": {"kind": "dielectric"}})
    coils = item["sensitivity_complex"]
    torch.testing.assert_close(coils.abs().square().sum(0), torch.ones(N, N))
    assert (item["input"] - item["target"]).abs().max() < 5e-3
    seeded = _session(preset)
    for key in ("t1", "t2", "adc"):
        torch.testing.assert_close(_maps(item)[key], _maps(seeded)[key])
    # The transmit field falls off from the centre, more at the higher field.
    a, b = (_images(i, "target")[0] for i in (item, seeded))
    assert not torch.allclose(a / a.max(), b / b.max(), atol=0.05)
