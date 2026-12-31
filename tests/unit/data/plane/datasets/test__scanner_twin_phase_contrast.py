"""``data.scanner_twin.item: phase_contrast``: a velocity-encoded scan and its truth. SIMULATED."""

import copy
import inspect
import math
from typing import Any

import pytest
import torch

pytest.importorskip(
    "spectramr_io.phase_contrast", reason="needs a spectramr_io with velocity scans"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_phase_contrast import VESSELS_OF
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_phase_contrast import _blood, _lumen
from spectramr.data.plane_spec.scanner_twin_velocity import VelocityEncoding
from spectramr.infrastructure.physics.fft_ops import fft2c

N = 32
DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]
FOV = {"heart": 380.0, "abdomen": 400.0, "brain": 224.0}
FOUR = VelocityEncoding(1.5, "four_point_reference", ("x", "y", "z"))
TWO = VelocityEncoding(1.5, "two_point", ("z",))


def _scanner(
    block=None, *, anatomy="heart", encoding=TWO, preset=None, device="cpu", kspace=True, **over
):
    quiet = {"snr0": {anatomy: 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
    row: dict[str, Any] = {
        "item": "phase_contrast", "matrix": N, "fov_mm": {anatomy: FOV[anatomy]},
        "patients": [f"{anatomy}/healthy"],
        "protocols": {"pc": {"family": "phase_contrast", "tr_ms": 20, "te_ms": 6, "flip_deg": 20,
                             "min_amplitude": 0.05}},
        "protocol_of": {anatomy: ["pc"]},
        "scanners": {"a": quiet | (preset or {})},
        "phase_contrast": block or {},
    }  # fmt: skip
    config = ScannerTwinConfigSchema(**copy.deepcopy(row | over))
    scanner: Any = TwinScanner.for_item(config, serves_kspace=kspace)
    scanner.device, scanner.encoding = torch.device(device), encoding
    return scanner


def _item(scanner, item_seed=5, patient_seed=3):
    [name] = scanner.classes
    return item_kind("phase_contrast").build(
        scanner, protocol="pc", patient_class=name, preset="a", patient_seed=patient_seed,
        item_seed=item_seed, coil_seed=1,
    )  # fmt: skip


def _decoded(images, venc):
    turn = images[1:] * images[:1].conj()
    return turn.angle() * venc[:, None, None, None] / math.pi


@pytest.mark.parametrize("device", DEVICES)
def test_the_keys_phase_contrast_recon_reads(device):
    item = _item(_scanner(encoding=FOUR, device=device))
    c, e, t = 4, 4, 1
    shapes = {
        "input": (c, e, t, N, N), "coil_maps": (c, N, N), "mask": (e, t, N, N),
        "target": (e, t, N, N), "image_ref": (e, t, N, N), "velocity": (3, t, N, N),
        "velocity_cm_s": (3, t, N, N), "venc": (3,), "venc_cm_s": (3,), "vessel_mask": (N, N),
        "inlet_mask": (3, N, N), "voxel_size_mm": (3,), "n_slices": (), "scale": (),
    }  # fmt: skip
    for key, shape in shapes.items():
        assert item[key].shape == shape, key
        assert item[key].device.type == device or key == "n_slices", key
    for key in ("input", "target", "image_ref", "coil_maps"):
        assert item[key].dtype == torch.complex64, key
    assert item["venc"].tolist() == pytest.approx([1.5] * 3, rel=1e-4)
    assert item["vessel_mask"].any()


@pytest.mark.parametrize("anatomy", list(FOV))
def test_the_reference_decodes_to_the_true_velocity(anatomy):
    """Sign, unit and direction in one number: the other sign is worse than no velocity at all. A pixel of 12.5 mm
    is wider than a renal vein, and the tissue beside it decides what it shows."""
    item = _item(_scanner(anatomy=anatomy, matrix=64))
    blood = item["vessel_mask"] > 0
    truth = item["velocity"][..., blood]
    found = _decoded(item["image_ref"], item["venc"])[..., blood]
    assert (found - truth).norm() < 0.35 * truth.norm() < (found + truth).norm()


def test_the_images_and_maps_explain_the_input():
    item = _item(_scanner(preset={"acceleration": 2.0}, matrix=64))
    seen = fft2c(item["coil_maps"][:, None, None] * item["target"]) * item["mask"]
    # The maps and the image are both means over a pixel, so their product is close, not equal.
    assert (seen - item["input"]).norm() < 0.05 * item["input"].norm()
    assert not item["input"][:, item["mask"] == 0].any()


@pytest.mark.parametrize("device", DEVICES)
def test_a_uniform_target_has_the_shading_of_the_coils_taken_out(device):
    """The images change by one real factor for every encoding, so the velocity does not."""
    ring = {"coils": {"kind": "dielectric"}}
    same, uniform = (
        _item(_scanner(encoding=FOUR, preset=ring | more, device=device, matrix=64))
        for more in ({}, {"target_receive": "uniform"})
    )
    for key in same.keys() - {"target", "image_ref", "metadata"}:
        assert torch.equal(same[key], uniform[key]), key
    assert torch.equal(uniform["target"], uniform["image_ref"])
    inside = same["target"].abs()[0, 0] > 0.1
    ratio = (same["target"] / uniform["target"])[:, 0, inside]
    assert ratio.imag.abs().max() < 1e-5 and (ratio - ratio[:1]).abs().max() < 1e-5
    assert ratio.real.max() / ratio.real.min() > 1.2
    phases = [_decoded(item["target"], item["venc"])[..., inside] for item in (same, uniform)]
    assert (phases[0] - phases[1]).abs().max() < 1e-4
    seen = fft2c(same["coil_maps"][:, None, None] * uniform["target"])
    shaded = fft2c(same["coil_maps"][:, None, None] * same["target"])
    assert (shaded - same["input"]).norm() < 0.3 * (seen - same["input"]).norm()


def test_a_cine_changes_over_the_beat_and_draws_lines_per_phase():
    block = {"heart_phases": 3, "line_sampling": "per_phase"}
    scanner = _scanner(block, preset={"acceleration": 3.0})
    item = _item(scanner)
    assert item["input"].shape == (4, 2, 3, N, N) and item["velocity"].shape == (1, 3, N, N)
    assert not torch.equal(item["velocity"][:, 0], item["velocity"][:, 2])
    lines = item["mask"][..., 0]
    assert torch.equal(lines[0], lines[1])  # the encodings share them
    assert not torch.equal(lines[0, 0], lines[0, 1])
    _, [(_, _, played)] = scanner.plays("heart", "pc", "a", 5)
    assert played == lines[0].flatten().nonzero().flatten().tolist()


def test_a_stenosis_is_faster_and_keeps_the_volume_flow():
    jet = {"vessel": "aorta", "narrowing": [0.5, 0.5]}
    open_, tight = (_item(_scanner(b, matrix=64)) for b in ({}, {"jet": jet}))
    assert tight["velocity"].abs().amax() > 1.5 * open_["velocity"].abs().amax()
    flows = [float((i["velocity"] * i["inlet_mask"][:, None]).sum()) for i in (open_, tight)]
    assert flows[0] < 0  # the descending aorta runs against z
    assert flows[1] == pytest.approx(flows[0], rel=0.25)


def test_the_noise_is_that_of_the_preset_and_in_the_input_alone():
    quiet, loud = (_item(_scanner(preset={"snr0": {"heart": s}})) for s in (1e6, 100.0))
    torch.testing.assert_close(
        quiet["target"] * quiet["scale"], loud["target"] * loud["scale"], rtol=1e-5, atol=1e-7
    )

    def spread(snr0):
        item = _item(_scanner(preset={"snr0": {"heart": snr0}}))
        return (item["input"] * item["scale"] - quiet["input"] * quiet["scale"]).abs().std()

    assert spread(100.0) == pytest.approx(2 * float(spread(200.0)), rel=0.02)


def test_errors_and_the_converter_reach_the_input_alone():
    quiet = _item(_scanner())
    for preset in ({"errors": {"eddy": [[0.02, 10.0]]}}, {"digitiser": {"bits": 6}}):
        item = _item(_scanner(preset=preset))
        torch.testing.assert_close(
            item["target"] * item["scale"], quiet["target"] * quiet["scale"], rtol=1e-5, atol=1e-7
        )
        assert (item["input"] * item["scale"] - quiet["input"] * quiet["scale"]).abs().amax() > 1e-5


def test_the_seeds_decide_the_item_and_the_patient_owns_the_blood():
    scanner = _scanner({"speed_scale": [0.5, 1.5]}, preset={"snr0": {"heart": 6.0}})
    one, again, other = _item(scanner), _item(scanner), _item(scanner, item_seed=6)
    for key, value in one.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, again[key]), key
    assert torch.equal(one["velocity"], other["velocity"])
    assert not torch.equal(one["input"], other["input"])
    assert not torch.equal(one["velocity"], _item(scanner, patient_seed=4)["velocity"])


def test_the_image_item_holds_phases_and_velocity():
    item = _item(_scanner(encoding=FOUR, kspace=False))
    assert item["input"].shape == (4, N, N) and item["target"].shape == (3, N, N)
    assert item["input"].dtype == item["target"].dtype == torch.float32
    blood = item["vessel_mask"] > 0
    turn = torch.exp(1j * (item["input"][1:] - item["input"][:1])).angle() * 1.5 / math.pi
    error = (turn - item["target"])[..., blood].norm()
    assert error < 0.35 * item["target"][..., blood].norm()


@pytest.mark.parametrize("anatomy", list(FOV))
def test_every_patient_has_every_vessel(anatomy):
    """A stenosis of a vessel one patient lacks would stop a run at that patient."""
    for vessel in VESSELS_OF[anatomy]:
        scanner = _scanner({"jet": {"vessel": vessel}}, anatomy=anatomy, matrix=64)
        for seed in range(12):
            maps = scanner.render(f"{anatomy}/healthy", seed)
            beat = _blood(scanner.config.phase_contrast, anatomy, maps, seed)
            assert _lumen(maps, beat.vessel).any(), (vessel, seed)


def test_an_unreachable_venc_is_refused_with_its_protocol():
    slow = VelocityEncoding(0.01, "two_point", ("z",))
    with pytest.raises(ValueError, match=r"scanner_twin\.protocols\.pc: "):
        _scanner(encoding=slow).full_sequence("heart", "pc", 8.0)


def test_no_scan_is_played_to_learn_the_noise_level(monkeypatch):
    from spectramr_io import scanner_twin as engine

    silent, play = [], engine.play

    def spy(*args, **kw):
        silent.append(kw.get("readouts") is not None and not any(kw["readouts"]))
        return play(*args, **kw)

    monkeypatch.setattr(engine, "play", spy)
    _item(_scanner(preset={"snr0": {"heart": 6.0}}))
    assert not any(silent)


def test_the_lumen_is_made_for_a_through_plane_direction_alone(monkeypatch):
    from spectramr.data.plane.datasets import _scanner_twin_phase_contrast as module

    monkeypatch.setattr(module, "_lumen", lambda *a: pytest.fail("not read"))
    item = _item(_scanner(encoding=VelocityEncoding(1.5, "two_point", ("x",))))
    assert "inlet_mask" not in item and item["metadata"]["flow_vessel"]


def test_arteries_along_their_path_decode_where_discs_do_not():
    from spectramr_io.vessel_flow import add_cerebral_vessels

    if "footprint" not in inspect.signature(add_cerebral_vessels).parameters:
        pytest.skip("needs a spectramr_io that draws the arteries along their path")
    error = {}
    for how in ("disc", "path"):
        scanner = _scanner({"cerebral_vessels": how}, anatomy="brain", encoding=FOUR, matrix=96)
        item = _item(scanner)
        inside = item["velocity"][0, 0].abs() > 0.1
        assert inside.any()
        found = _decoded(item["target"], item["venc"])[0, 0]
        error[how] = float((found - item["velocity"][0, 0])[inside].square().mean().sqrt())
        assert item["inlet_mask"].sum() > 0
    assert error["path"] < 0.5 * error["disc"], error


def test_ideal_spoiling_of_a_slice_is_that_of_the_library(monkeypatch):
    """The option reaches the scan and changes the signal of tissue that keeps some of it at a TR of 20 ms."""
    from spectramr_io import phase_contrast

    given, run = [], phase_contrast.acquire_phase_contrast

    def spied(*args, **kwargs):
        given.append(kwargs.get("ideal_spoiling", False))
        return run(*args, **kwargs)

    monkeypatch.setattr(phase_contrast, "acquire_phase_contrast", spied)
    pc = {"family": "phase_contrast", "tr_ms": 20, "te_ms": 6, "flip_deg": 20, "min_amplitude": 0.05}
    plain, ideal = (
        _item(_scanner(protocols={"pc": pc | on})) for on in ({}, {"ideal_spoiling": True})
    )
    assert given == [False, True]
    assert (plain["target"] - ideal["target"]).norm() > 1e-2 * plain["target"].norm()


def test_the_tissue_and_a_painted_vessel_lose_their_r2_prime():
    pytest.importorskip("spectramr_io.tissue_dephasing")
    images = [
        (item := _item(_scanner(anatomy="brain", r2_prime=name)))["target"].abs() * item["scale"]
        for name in ("off", "published")
    ]
    assert 0.9 < float(images[1].mean() / images[0].mean()) < 0.99
