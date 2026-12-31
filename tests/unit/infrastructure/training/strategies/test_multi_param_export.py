"""Every output of the universal network leaves the held-out pass with units and uncertainty."""

from __future__ import annotations

import json
from types import SimpleNamespace

import h5py
import pytest
import torch

from spectramr.data.plane.writers.session_export import SessionOutputWriter
from spectramr.infrastructure.training.strategies.multi_param_export import (
    export_outputs,
    session_fields,
)
from spectramr.models.generators.multi_contrast_unrolled_mapping import MultiContrastUnrolledMapping

_CFG = SimpleNamespace(likelihood="laplace", universal=SimpleNamespace(synthesis=SimpleNamespace(
    contrasts=[1]
)))  # fmt: skip


def _outputs() -> dict[str, torch.Tensor]:
    net = MultiContrastUnrolledMapping(
        in_channels=2, num_coils=2, image_size=(16, 16), num_cascades=1, features=4,
        base_channels=4, depth=2, adc_scale=1e-3, adc_from_diffusion=True, uncertainty=True,
        num_seg_classes=1, synthesis=True, healthy=True, sharpening="learned_prior",
        error_outputs=["b0_hz", "b1", "delay_us", "motion"],
    ).eval()  # fmt: skip
    x = torch.rand(2, 2, 16, 16)
    with torch.no_grad():
        return net(x, **net.synthetic_forward_probe_kwargs(x))


def test_every_output_has_units_and_its_predicted_deviation():
    fields = session_fields(_CFG, _outputs())
    for name in ("t1_ms", "t2_ms", "pd", "adc"):
        assert f"{name}_log_std" in fields
    for name in ("synthesis", "sharp", "b0_hz", "b1", "delay_us", "motion", "healthy_model_image"):
        assert fields[f"{name}_std"][1] == fields[name][1], name
    assert "added_detail" in fields and "lesion_mask" in fields
    assert "NOT measured" in fields["added_detail"][2]
    text = fields["unlike_healthy_training_data"][2]
    assert "unlike the healthy training data" in text and "Not a probability of disease" in text
    # Laplace with log variance 0: std of the normalised value is sqrt(2), times the unit's scale.
    assert float(fields["b0_hz_std"][0].mean()) == pytest.approx(30 * 2**0.5, rel=1e-5)


def test_an_output_without_a_description_is_refused():
    with pytest.raises(ValueError, match="no units"):
        session_fields(_CFG, {"surprise": torch.zeros(1)})


def test_one_file_per_item_with_the_request(tmp_path):
    batch = {
        "file_id": ["a-session", "b-session"],
        "scale": torch.tensor([2.0, 3.0]),
        "acquisition_params": [
            {"TR_ms": 500.0},
            {"TR_ms": torch.tensor([4000.0, 4000.0]), "sequence": ["fse", "fse"]},
        ],
    }
    writer = SessionOutputWriter(tmp_path, {})
    export_outputs(writer, _CFG, _outputs(), batch, 0)
    assert len(writer.paths) == 2
    with h5py.File(writer.paths[1]) as f:
        assert f.attrs["scale"] == 3.0
        assert json.loads(f.attrs["synthesis_request"]) == [
            {"TR_ms": 4000.0, "sequence": "fse"}
        ]
        assert f["t1_ms"].shape == (1, 16, 16)


def test_a_measured_session_is_written_with_its_checks_and_no_claim_of_truth(tmp_path):
    pred = _outputs()
    size, contrasts = pred["contrasts"].shape[:2]
    image = pred["contrasts"].shape[-2:]
    batch = {
        "free_contrast_gain": torch.ones(size, dtype=torch.bool),
        "reference_contrasts": pred["contrasts"] * 2,
        "contrast_kspace": torch.ones(size, contrasts, 2, *image, dtype=torch.complex64),
        "contrast_mask": torch.ones(size, contrasts, *image),
        "sensitivity_complex": torch.ones(size, 2, *image, dtype=torch.complex64),
        "observed_contrasts": torch.ones(size, contrasts, *image),
        "acquisition_params": [{"TR_ms": 500.0, "TE_ms": 15.0, "TI_ms": 0.0, "b_s_per_mm2": 0.0}]
        * contrasts,
        "scale": torch.ones(size, contrasts),
        "value_sources": ["{}"] * size,
    }
    cfg = SimpleNamespace(
        likelihood="laplace",
        universal=SimpleNamespace(synthesis=SimpleNamespace(contrasts=[1]), replay=object()),
    )
    writer = SessionOutputWriter(tmp_path, {})
    export_outputs(writer, cfg, pred, batch, 0)
    with h5py.File(writer.paths[0]) as f:
        assert "no tissue map" in f.attrs["truth_note"]
        assert f.attrs["value_sources"] == "{}"
        assert f.attrs["scale"].shape == (contrasts,)
        assert f["error_against_repetition_average"][()] == pytest.approx([0.5] * contrasts)
        assert f["replay_relative_error"].shape == (contrasts,)
        assert f["t1_ms"].attrs["units"] == "ms"
    batch["has_reference_contrasts"] = torch.zeros(size, dtype=torch.bool)
    alone = SessionOutputWriter(tmp_path / "alone", {})
    export_outputs(alone, cfg, pred, batch, 0)
    with h5py.File(alone.paths[0]) as f:
        assert "error_against_repetition_average" not in f
