"""Lesion rows of a pass and the ADC that follows from two b-values."""

import math

import torch

from spectramr.infrastructure.training.condition_lesion import LesionRows, lesion_adc


def test_rows_skip_healthy_scans_and_adc_recovers_the_target():
    mask = torch.zeros(3, 1, 4, 4)
    mask[:2, :, 1:3, 1:3] = 1.0
    signal = torch.tensor([1.0, math.exp(-1000 * 0.6e-3), 1.0]).view(3, 1, 1, 1)
    target = signal * torch.ones(3, 1, 4, 4)
    rows = LesionRows()
    rows.observe(
        target * 1.1,
        target,
        target,
        {
            "lesion_mask": mask,
            "scale": torch.tensor([2.0, 2.0, 2.0]),
            "b_values": torch.tensor([0.0, 1000.0, 0.0]),
            "subject_id": ["a", "a", "healthy"],
            "contrast": ["dwi_b0", "dwi_b1000", "dwi_b0"],
            "lesion_cnr": torch.tensor([[0.5], [-6.0], [0.0]]),
        },
    )
    out = rows.rows()
    assert [r["subject_id"] for r in out] == ["a", "a"]
    assert out[0]["mean_target"] == 2.0 and out[0]["nmse_input"] == 0.0
    assert [r["cnr"] for r in out] == [0.5, -6.0]
    (adc,) = lesion_adc(out)
    assert math.isclose(adc["adc_target"], 0.6e-3, rel_tol=1e-5)
    assert adc["adc_error_input"] < 1e-9
