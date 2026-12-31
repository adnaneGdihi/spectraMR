"""``data.scanner_twin.item: series``: a BOLD run, its target and its truth. All data is SIMULATED."""

import copy
import math
from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.functional_series", reason="needs a spectramr_io with BOLD runs")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.core.metrics.bold_activation import BoldAmplitudeError
from spectramr.core.metrics.context import MetricContext
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_series import SeriesScanner, echo_spacing
from spectramr.data.plane.datasets._scanner_twin_targets import pooled
from spectramr.infrastructure.physics.epi_forward import apply_epi_distortion

N, T = 32, 16
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
EPI = {"family": "echo_planar", "tr_ms": 2000, "te_ms": 30, "flip_deg": 77, "dwell_us": 8.0}


def _config(functional: dict[str, Any] | None = None, **over: Any):
    scanner = {"snr0": {"brain": 50.0}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
    scanner |= over.pop("scanner", {})
    run = {"volumes": T, "paradigm": {"kind": "blocks", "on_s": 8.0, "off_s": 8.0}, "regions": 2}
    row: dict[str, Any] = {
        "item": "series",
        "patients": ["brain/healthy"],
        "protocols": {"bold": EPI},
        "protocol_of": {"brain": ["bold"]},
        "scanners": {"a": scanner},
        "corrects": ["noise"],
        "play_sum": "tissues",
        "functional": run | (functional or {}),
    }
    return ScannerTwinConfigSchema(matrix=N, fov_mm={"brain": 224.0}, **copy.deepcopy(row | over))


def _item(config, item_seed=5, device="cpu"):
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    scanner.device = torch.device(device)
    return item_kind("series").build(
        scanner, protocol="bold", patient_class="brain/healthy", preset="a",
        patient_seed=3, item_seed=item_seed, coil_seed=1,
    )  # fmt: skip


@pytest.mark.parametrize("device", DEVICES)
def test_the_keys_of_one_slice(device):
    item = _item(_config(), device=device)
    shapes = {
        "input": (T, N, N), "target": (T, N, N), "activation": (1, N, N),
        "amplitude_per_s": (1, N, N), "courses": (T, 2), "design": (T, 1), "slice_times_s": (T,),
        "motion": (T, 3), "b0_shift_hz": (T,), "b0_hz": (1, N, N), "lesion_mask": (1, N, N),
        "te_s": (), "echo_spacing_s": (), "phase_encode_polarity": (), "scale": (),
    }  # fmt: skip
    for key, shape in shapes.items():
        assert item[key].shape == shape, key
        assert item[key].dtype == torch.float32 and item[key].device.type == device, key
    assert float(item["input"].amax()) == pytest.approx(1.0, rel=0.5)
    assert item["activation"].any() and not item["motion"].any()


def test_a_volume_puts_the_slices_last():
    item = _item(_config({"slices": 2}))
    assert item["input"].shape == item["target"].shape == (T, N, N, 2)
    assert item["activation"].shape == (1, N, N, 2) and item["design"].shape == (T, 2, 1)
    # Interleaved: the second slice is excited half a volume later.
    late = item["slice_times_s"][0, 1] - item["slice_times_s"][0, 0]
    assert float(late) == pytest.approx(1.0, abs=1e-3)


def test_a_schedule_plays_the_events_it_names_and_the_response_has_the_shape_it_is_given():
    blocks = _item(_config())
    onsets = [8.0 + 16.0 * i for i in range(math.ceil((2.0 * T - 8.0) / 16.0))]
    same = {"kind": "schedule", "conditions": [{"onsets_s": onsets, "durations_s": 8.0}]}
    assert torch.equal(_item(_config({"paradigm": same}))["design"], blocks["design"])
    early = _item(_config({"hrf": {"response_delay_s": 3.0, "spread": 0.0}}))
    kept = _item(_config({"hrf": {"response_delay_s": 6.0}}))
    assert torch.equal(kept["input"], blocks["input"])
    assert early["design"][:8].sum() > 1.2 * blocks["design"][:8].sum()
    flat = _item(_config({"hrf": {"undershoot_fraction": 0.0, "spread": 0.0}}))
    dips = _item(_config({"hrf": {"undershoot_fraction": 0.5, "spread": 0.0}}))
    assert flat["design"].min() >= -1e-6 > dips["design"].min()
    soon = _item(_config({"paradigm": {"kind": "blocks", "on_s": 8.0, "off_s": 8.0, "start_s": 0.0}}))
    assert soon["design"][:4].sum() > blocks["design"][:4].sum()


def test_the_seed_decides_the_run():
    config = _config({"paradigm": {"kind": "events", "conditions": 2, "gap_s": [2.0, 6.0]}})
    one, again, other = _item(config), _item(config), _item(config, item_seed=6)
    for key, value in one.items():
        assert torch.equal(value, again[key]), key
    assert not torch.equal(one["design"], other["design"])
    assert one["design"].shape == (T, 2) and one["design"].abs().amax(0).gt(0).all()


def test_denoising_differs_by_the_noise_alone():
    """The input of a scanner without noise is the target of one with it."""
    quiet = _item(_config(scanner={"snr0": {"brain": 1e7}}))
    item = _item(_config())
    want = quiet["input"] * quiet["scale"]
    torch.testing.assert_close(item["target"] * item["scale"], want, atol=1e-4, rtol=1e-4)
    assert (item["input"] - item["target"]).norm() > 1e-3 * item["target"].norm()


def test_the_target_of_motion_correction_is_still():
    walk = {"kind": "walk", "walk_mm": 1.0, "jerk_rate": 0.0}
    nuisance = {"motion": walk | {"step_mm": 1.0, "step_deg": 1.0}}
    item = _item(_config({"nuisance": nuisance}, corrects=["motion"]))
    assert item["motion"].any()
    moved = (item["input"][-1] - item["input"][0]).norm()
    still = (item["target"][-1] - item["target"][0]).norm()
    assert moved > 2 * still
    # Noise stays the task of nobody: the target has its own draw of it.
    assert not torch.equal(item["input"][0], item["target"][0])


def test_the_true_field_and_echo_spacing_explain_the_distortion():
    """The sign and the axis, in one number: the other sign is worse than doing nothing."""
    item = _item(_config(corrects=["b0"], scanner={"b0_hz_max": 40.0, "snr0": {"brain": 1e7}}))
    assert item["echo_spacing_s"] > 0
    spacing = float(item["echo_spacing_s"] * item["phase_encode_polarity"])

    def left(t_esp: float) -> float:
        warped = apply_epi_distortion(
            item["target"][None], item["b0_hz"][None], t_esp=t_esp, phase_encode_axis=-2
        )[0]
        return float((warped - item["input"]).norm() / item["input"].norm())

    assert left(spacing) < left(0.0) < left(-spacing)


def test_the_truth_is_what_a_linear_model_finds():
    """Units, scale and layout of the truth: the quiet target gives the amplitude back."""
    item = _item(_config({"amplitude_per_s": 1.0}))
    context = MetricContext(
        bold_design=item["design"][None], bold_amplitude=item["amplitude_per_s"][None],
        bold_activation=item["activation"][None], bold_te_s=item["te_s"][None],
    )  # fmt: skip
    error = BoldAmplitudeError()(item["target"][None], context=context)
    assert float(error) < 0.35


def test_a_refocused_train_shows_less_of_the_activation():
    """The 180 leaves the centre of k-space the fall of R2 alone, so the signal changes less."""

    def change(family: str) -> float:
        item = _item(_config(protocols={"bold": EPI | {"family": family}}, corrects=["noise"]))
        active = item["target"][:, item["activation"][0] > 0]
        return float(active.std(dim=0).mean() / active.mean())

    assert change("spin_echo_planar") < 0.7 * change("echo_planar")


def test_a_line_per_excitation_has_no_echo_spacing():
    gre = {"family": "gradient_echo", "tr_ms": 60, "te_ms": 30, "flip_deg": 12}
    config = _config({"volumes": 10}, protocols={"bold": gre}, corrects=["noise"])
    scanner = TwinScanner.for_item(config, serves_kspace=False)
    assert isinstance(scanner, SeriesScanner)
    assert echo_spacing(scanner.full_sequence("brain", "bold", 5.0)[1])[0] == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_suppressed_fat_no_longer_lies_beside_the_head_in_input_and_target(device):
    """Echo-planar fat is displaced along the phase encode, so it leaves the outline of the head."""
    config = _config()
    plain = _item(config, device=device)
    dark = _item(_config(protocols={"bold": EPI | {"fat_suppression": 1.0}}), device=device)
    maps = TwinScanner.for_item(config, serves_kspace=False).render("brain/healthy", 3)
    air = (pooled(maps, maps.pd)[0] == 0).to(device)
    assert air.sum() > N
    for key in ("input", "target"):
        fat, none = ((i[key] * i["scale"])[:, air].square().sum() for i in (plain, dark))
        assert none < 0.5 * fat, key
    assert torch.equal(plain["courses"], dark["courses"])
