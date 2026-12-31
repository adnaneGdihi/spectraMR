"""The error targets are what the item's scanner holds."""

from types import SimpleNamespace

import pytest
import torch

from spectramr.data.plane.datasets._scanner_twin_truth import error_truth


def test_fields_are_pooled_and_sizes_read_from_the_drawn_row():
    maps = SimpleNamespace(pd=torch.ones(4, 4), oversample=2)
    b0 = torch.arange(16.0).reshape(4, 4)
    row = SimpleNamespace(
        gradient_delay_us=(1.0, 2.0, 0.0),
        motion=SimpleNamespace(translation_mm=3.0, rotation_deg=4.0),
    )
    out = error_truth(
        SimpleNamespace(scanner=SimpleNamespace(b0_hz=b0, b1_scale=1.1), errors=row, carried=None),
        maps,
    )
    assert out["error_b0_hz"].tolist() == [[[2.5, 4.5], [10.5, 12.5]]]
    torch.testing.assert_close(out["error_b1"], torch.full((1, 2, 2), 1.1))
    assert out["error_delay_us"].tolist() == [1.0, 2.0, 0.0]
    assert out["error_motion"].tolist() == [3.0, 4.0]
    none = SimpleNamespace(
        scanner=SimpleNamespace(b0_hz=0.0, b1_scale=1.0), errors=None, carried=None
    )
    assert not error_truth(none, maps)["error_motion"].any()


def _built(scanner, corrects=None, **preset):
    from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
    from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

    config = ScannerTwinConfigSchema(
        matrix=32,
        patients=["brain/healthy"],
        protocols={"p": {"tr_ms": 500, "te_ms": 15, "dwell_us": 20}},
        protocol_of={"brain": ["p"]},
        scanners={
            scanner: {"snr0": {"brain": 1e6}, "acceleration": 1.0, "b1_range": (1, 1)} | preset
        },
        corrects=corrects,
    )
    return TwinScanner(config, serves_kspace=False).build(
        "p", preset=scanner, patient_class="brain/healthy", patient_seed=3, item_seed=5, coil_seed=1
    )


def test_the_displacement_target_says_where_the_input_shows_a_voxel():
    pytest.importorskip("spectramr_io.scanner_gradients")
    bent = {"x": {"x3-3xy2": 8.0}, "y": {"3x2y-y3": 8.0}, "radius_mm": 112.0}
    item = _built(
        "a",
        ["gradient_nonlinearity", "noise"],
        errors={"gradient_nonlinearity": bent},
        b0_hz_max=0.0,
    )
    shift = item["target_displacement_mm"]
    assert shift.shape == (2, 32, 32) and shift.abs().max() > 4
    y, x = torch.meshgrid(*[torch.linspace(-1, 1, 33)[:-1] + 1 / 32] * 2, indexing="ij")
    grid = torch.stack([x, y], -1)
    moved = shift.permute(1, 2, 0) * (2 / 224.0)

    def error(sign):
        warped = torch.nn.functional.grid_sample(
            item["input"][None], (grid + sign * moved)[None], align_corners=False
        )[0]
        return float((warped - item["target"]).square().sum())

    assert error(1) < error(0) < error(-1)


def test_a_uniform_receive_target_is_free_of_the_coils_shading():
    pytest.importorskip("spectramr_io.scanner_fields")
    coils = {"coils": {"kind": "loop_ring"}, "field_t": 1.5, "b0_hz_max": 0.0}
    same = _built("a", **coils)
    uniform = _built("a", ["receive_bias", "noise"], target_receive="uniform", **coils)
    assert torch.equal(same["input"], uniform["input"])
    ratio = same["target"] / uniform["target"].clamp_min(1e-9)
    inside = same["target"] > 0.1
    assert ratio[inside].max() / ratio[inside].min() > 1.2
