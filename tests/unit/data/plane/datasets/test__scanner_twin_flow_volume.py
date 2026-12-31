"""``phase_contrast.volume`` on a small slab of an abdomen. All data is SIMULATED."""

import math
from typing import Any

import pytest
import torch

pytest.importorskip(
    "spectramr_io.phase_contrast_volume", reason="needs a spectramr_io with slab phase contrast"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.core.metrics.context import MetricContext
from spectramr.core.metrics.flow_metrics import ConsistencyOfMass, NormalisedDivergence
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_flow_volume import FlowVolumeScanner
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_kinds import item_kind
from spectramr.data.plane.datasets._scanner_twin_play import coils_of
from spectramr.data.plane_spec.scanner_twin_velocity import VelocityEncoding
from spectramr.infrastructure.physics.fft_ops import sense_forward
from spectramr.infrastructure.physics.signal_models.flow_encoding import phase_difference

N, NZ, T, C = 64, 6, 2, 4
PC = {"family": "phase_contrast", "tr_ms": 8, "te_ms": 4.0, "flip_deg": 15}


def _scanner(block=None, *, preset=None, protocol=None, kspace=True, scheme=None, device="cpu", **over):
    config = ScannerTwinConfigSchema(
        matrix=N, fov_mm={"abdomen": 224.0}, n_coils=C, item="phase_contrast",
        patients=["abdomen/healthy"], protocols={"pc": PC | (protocol or {})},
        protocol_of={"abdomen": ["pc"]},
        scanners={"a": {"snr0": {"abdomen": 1e7}, "acceleration": 1.0, "b0_hz_max": 0.0}
                  | (preset or {})},
        phase_contrast={"heart_phases": T, "volume": {"partitions": NZ, "slice_mm": 3.0}}
        | (block or {}), **over,
    )  # fmt: skip
    scanner = TwinScanner.for_item(config, serves_kspace=kspace)
    scheme = scheme or VelocityEncoding(2.0, "four_point_reference", ("x", "y", "z"))
    scanner.encoding, scanner.device = scheme, torch.device(device)
    return scanner


def _item(block=None, *, patient=3, item_seed=5, **kwargs) -> dict[str, Any]:
    scanner = _scanner(block, **kwargs)
    return item_kind("phase_contrast").build(
        scanner, protocol="pc", patient_class="abdomen/healthy", preset="a",
        patient_seed=patient, item_seed=item_seed, coil_seed=1,
    )  # fmt: skip


@pytest.fixture(scope="module")
def full():
    return _item()


def _decoded(item):
    images = item["image_ref"][None]
    phase = phase_difference(images[:, 1:], images[:, :1])[0]
    return phase * item["venc"][:, None, None, None, None] / math.pi


def test_the_keys_and_shapes_of_a_volume(full):
    shapes = {k: tuple(v.shape) for k, v in full.items() if isinstance(v, torch.Tensor)}
    grid = (N, N, NZ)  # x, then the phase-encoded y and z
    assert shapes == {
        "input": (C, 4, T, *grid),
        "mask": (4, T, 1, N, NZ),
        "coil_maps": (C, *grid),
        "target": (4, T, *grid),
        "image_ref": (4, T, *grid),
        "velocity": (3, T, *grid),
        "venc": (3,),
        "vessel_mask": grid,
        "inlet_mask": (3, *grid),
        "outlet_mask": (3, *grid),
        "voxel_size_mm": (3,),
        "n_slices": (),
        "scale": (),
    }
    assert int(full["n_slices"]) == N
    assert full["voxel_size_mm"].tolist() == [3.5, 3.5, 3.0]


def test_the_reference_decodes_to_the_true_velocity(full):
    vessel, truth = full["vessel_mask"] > 0, full["velocity"]
    error = (_decoded(full) - truth)[:, :, vessel].square().mean().sqrt()
    # Partial volume at the wall and the truncated Fourier sum, not a wrong axis or sign.
    assert error < 0.15 * truth[2][:, vessel].square().mean().sqrt()


def test_the_flow_is_incompressible_and_the_same_through_both_planes(full):
    context = MetricContext(
        voxel_size_mm=full["voxel_size_mm"], foreground_mask=full["vessel_mask"],
        inlet_mask=full["inlet_mask"], outlet_mask=full["outlet_mask"],
    )  # fmt: skip
    truth = full["velocity"][None]
    assert ConsistencyOfMass()(truth, context=context) < 2.0  # percent
    assert ConsistencyOfMass()(_decoded(full)[None], context=context) < 5.0
    assert NormalisedDivergence()(truth, context=context) < 0.05


def test_the_images_and_maps_explain_the_input(full):
    maps, images = full["coil_maps"][None, :, None, None], full["image_ref"][None, None]
    modelled = sense_forward(images, maps, full["mask"][None, None])[0]
    # The maps of a pixel are the mean of its cells.
    assert (modelled - full["input"]).norm() < 0.08 * full["input"].norm()


def test_the_lines_are_drawn_over_both_encoded_axes_and_per_phase(full):
    item = _item({"line_sampling": "per_phase"}, preset={"acceleration": 4.0})
    mask = item["mask"]
    assert mask.mean() == pytest.approx(0.25, abs=0.01)
    assert not torch.equal(mask[0, 0], mask[0, 1])
    assert torch.equal(mask[0], mask[3])
    assert (item["input"].abs().sum((0, -3)) > 0).float().equal(mask[:, :, 0])
    same = _item(preset={"acceleration": 4.0})["mask"]
    assert torch.equal(same[0, 0], same[0, 1])
    torch.testing.assert_close(item["velocity"], full["velocity"])


def test_noise_and_errors_reach_the_input_alone(full):
    wrong = {"snr0": {"abdomen": 5.0}, "errors": {"gradient_delay_us": [2.0, 0.0, 0.0]}}
    item = _item(preset=wrong)
    reference = item["image_ref"] * item["scale"]
    torch.testing.assert_close(reference, full["image_ref"] * full["scale"])
    change = item["input"] * item["scale"] - full["input"] * full["scale"]
    assert change.norm() > 0.01 * (full["input"] * full["scale"]).norm()
    assert torch.equal(item["input"], _item(preset=wrong)["input"])
    assert not torch.equal(item["input"], _item(preset=wrong, item_seed=6)["input"])


def test_a_uniform_target_has_the_shading_of_the_coils_taken_out():
    ring = {"coils": {"kind": "dielectric"}}
    late = {"dummies": 1000}  # these coils spread B1, so the steady state is late
    same, uniform = (
        _item(preset=ring | more, protocol=late) for more in ({}, {"target_receive": "uniform"})
    )
    for key in same.keys() - {"target", "image_ref", "metadata"}:
        assert torch.equal(same[key], uniform[key]), key
    assert torch.equal(uniform["target"], uniform["image_ref"])
    inside = same["target"].abs()[0, 0] > 0.1
    ratio = (same["target"] / uniform["target"])[:, 0, inside]
    assert ratio.imag.abs().max() < 1e-5 and (ratio - ratio[:1]).abs().max() < 1e-5
    # The coils of the item hold no shading, so the factor is that of the coils of the scanner.
    scanner = _scanner(preset=ring, protocol=late)
    layer = scanner.layers("abdomen/healthy", 3, "a")[NZ // 2]
    gen = scanner.plays("abdomen", "pc", "a", 5)[0]
    condition = scanner.condition(gen, layer, "a", "abdomen", 1)
    rss = coils_of(condition.scanner, N).abs().square().sum(0).sqrt()
    torch.testing.assert_close(
        ratio.real[0], rss.mT[..., None].expand(N, N, NZ)[inside], rtol=1e-4, atol=1e-5
    )


def test_a_stenosis_is_faster_at_its_throat_and_keeps_the_volume_flow(full):
    jet = {"vessel": "aorta", "narrowing": [0.4, 0.4], "length_mm": 9.0, "centre_mm": 0.0}
    item = _item({"jet": jet})
    speed = [i["velocity"][2, 0].abs().amax((0, 1)) for i in (full, item)]
    assert speed[1][NZ // 2] > 1.2 * speed[0][NZ // 2]
    flows = [(i["velocity"] * i["inlet_mask"][:, None]).sum((0, 2, 3, 4)) for i in (full, item)]
    torch.testing.assert_close(flows[0], flows[1], rtol=0.1, atol=0.0)
    assert '"narrowing": 0.4' in item["metadata"]["blood"]
    assert item["metadata"]["flow_vessel"] == "aorta"


def test_the_image_item_holds_the_phases_and_the_velocity_of_a_volume():
    item = _item({"heart_phases": 1}, kspace=False)
    assert item["input"].shape == (4, N, N, NZ) and item["target"].shape == (3, N, N, NZ)
    assert "inlet_mask" not in item and "velocity" not in item
    decoded = (item["input"][3] - item["input"][0]).remainder(2 * math.pi)
    decoded = torch.where(decoded > math.pi, decoded - 2 * math.pi, decoded) * 2.0 / math.pi
    vessel = item["vessel_mask"].transpose(0, 1) > 0
    truth = item["target"][2][vessel]
    assert (decoded[vessel] - truth).square().mean() < 0.05 * truth.square().mean()


def test_what_cannot_be_scanned_is_refused_with_its_protocol():
    with pytest.raises(ValueError, match=r"scanner_twin\.protocols\.pc: "):
        _scanner(protocol={"tr_ms": 4.5}).full_sequence("abdomen", "pc", 3.0)


def test_the_provenance_of_a_volume_names_its_partitions():
    scanner = _scanner()
    assert isinstance(scanner, FlowVolumeScanner)
    stamp = scanner.stamp("pc")
    assert (stamp["partitions"], stamp["slice_mm"], stamp["scans"]) == (NZ, 3.0, 4 * T)


def test_every_partition_loses_its_r2_prime(full):
    pytest.importorskip("spectramr_io.tissue_dephasing")
    lossy = _item(r2_prime="published")
    levels = [float((item["target"].abs() * item["scale"]).mean()) for item in (full, lossy)]
    assert 0.8 < levels[1] / levels[0] < 0.99
