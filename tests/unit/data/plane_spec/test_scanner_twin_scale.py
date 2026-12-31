"""Simulated scans on the scale the k-space chain gives a measured one."""

from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.scanner_twin_route import scanner_twin_datasets
from spectramr.data.plane_spec.scanner_twin_options import scanner_twin_defects
from spectramr.data.plane_spec.scanner_twin_scale import DEFAULT_SCALE, input_scale_of

ON = {
    "enable_kspace_normalization": True,
    "kspace_scale_domain": "acs",
    "kspace_scale_reference": "input",
    "kspace_percentile": 0.99,
    "log_scaling_center_fraction": 0.125,
    "data_range": 1.0,
}
OFF = {"enable_kspace_normalization": False}


def _data(
    processing: dict,
    twin: dict | None = None,
    axis: int | None = -2,
    lines: int = 32,
    **data: Any,
) -> Any:
    block = {
        "matrix": 32, "n_coils": 4, "patients": ["brain/healthy"],
        "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"brain": ["t1w"]},
        "scanners": {"a": {"snr0": {"brain": 20.0}, "acceleration": 2.0, "center_fraction": 0.125}},
        "train_patients": 1, "probe_patients": 1, "heldout_patients": 1, "epoch_items": 1,
    } | (twin or {})  # fmt: skip
    return DataConfigSchema.model_validate(
        {
            "dataset_type": "scanner_twin",
            "domain": {"output": "kspace"},
            "acquisition": None
            if axis is None
            else {"phase_encode_axis": axis, "acquired_pe_lines": {"t1w": lines}},
            "processing": {"enable_image_normalization": False, **processing},
            "scanner_twin": block,
            **data,
        }
    )


@pytest.fixture(scope="module")
def served():
    built = {n: scanner_twin_datasets(_data(p), SeedPlan(master=7)) for n, p in _SIDES.items()}
    return {name: (train, probe[0]) for name, (train, probe) in built.items()}


_SIDES = {"on": ON, "off": OFF}


def test_the_scale_is_the_chain_s_own_and_reads_the_input_only(served):
    item = served["on"][1]
    spec = input_scale_of(_data(ON))
    assert spec is not None
    again = spec.compute_scale(item["measured_kspace"], reference="input")
    torch.testing.assert_close(again, torch.ones(()))  # the served input is on the scale
    acquired = item["mask"].bool().expand_as(item["measured_kspace"])
    assert (item["measured_kspace"][~acquired] == 0).all()
    raw = item["target"] * item["scale"]
    torch.testing.assert_close(raw, served["off"][1]["target"] * served["off"][1]["scale"])


def test_without_the_option_the_largest_input_pixel_sets_the_scale(served):
    from spectramr.infrastructure.physics.fft_ops import sense_adjoint

    item = served["off"][1]
    image = sense_adjoint(item["measured_kspace"][None], item["sensitivity_complex"][None])
    torch.testing.assert_close(image.abs().amax(), torch.tensor(1 / 1.5), rtol=1e-4, atol=1e-6)


def test_the_scale_is_stamped_and_changes_the_evaluation_digest(served):
    on, off = served["on"][0].evaluation, served["off"][0].evaluation
    assert off["input_scale"] == {"definition": DEFAULT_SCALE}
    assert on["input_scale"]["domain"] == "acs" and on["input_scale"]["measured_on"] == "input"
    assert on["digest"] != off["digest"]


@pytest.mark.parametrize(
    "processing, twin, axis, key",
    [
        ({"kspace_scale_domain": "image"}, {}, -2, "kspace_scale_domain"),
        ({"kspace_scale_reference": "target"}, {}, -2, "kspace_scale_reference"),
        ({"data_range": None}, {}, -2, "data_range"),
        ({}, {}, -1, "phase_encode_axis"),
        ({}, {}, None, "phase_encode_axis"),
        ({}, {"matrix": 64}, -2, "acquired_pe_lines"),
        ({"log_scaling_center_fraction": 0.25}, {}, -2, "log_scaling_center_fraction"),
        ({"enable_log_scaling": True}, {}, -2, "enable_log_scaling"),
    ],
)
def test_a_scale_that_is_not_that_of_the_input_is_refused(processing, twin, axis, key):
    keys = [k for k, _ in scanner_twin_defects(_data(ON | processing, twin, axis))]
    assert [k.rsplit(".", 1)[-1] for k in keys] == [key]


def test_the_lines_declared_are_those_the_protocol_acquires():
    short = {"protocols": {"t1w": {"tr_ms": 500, "te_ms": 15, "acquired_lines": 24}}}
    assert scanner_twin_defects(_data(ON, short, lines=24)) == []
    [(key, _)] = scanner_twin_defects(_data(ON, short))
    assert key == "data.acquisition.acquired_pe_lines"


@pytest.mark.parametrize("fraction, served", [(0.25, True), (0.125, False)])
def test_maps_are_estimated_only_from_calibration_lines_the_input_has(fraction, served):
    coils = {"maps": "espirit", "map_phase": "first_coil", "maps_acs_lines": 8}
    row = {"snr0": {"brain": 20.0}, "acceleration": 2.0, "center_fraction": fraction}
    twin = {"scanners": {"a": row | {"coils": coils}}}
    keys = [k for k, _ in scanner_twin_defects(_data(OFF, twin))]
    assert keys == ([] if served else ["data.scanner_twin.scanners.a.center_fraction"])


def test_the_full_declaration_is_served():
    assert scanner_twin_defects(_data(ON)) == []


@pytest.mark.parametrize("wrong", [{}, {"kspace_percentile": 0.95}, OFF])
def test_real_scans_mixed_in_take_the_declared_scale(wrong):
    real = {
        "dataset_type": "m4raw",
        "acquisition": {"phase_encode_axis": -1, "acquired_pe_lines": {"T1": 195}},
        "processing": {"enable_image_normalization": False, **ON, **wrong},
    }
    data = _data(ON, mixed={"real_share": 0.5, "real": real})
    keys = [k for k, _ in scanner_twin_defects(data)]
    assert [k for k in keys if k.startswith("data.mixed")] == [
        f"data.mixed.real.processing.{k}" for k in wrong
    ]
