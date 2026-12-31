"""The axis of the simulated lines against what the data block and the real side declare."""

from typing import Any

import pytest

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.data.mixed import real_data_config
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.scanner_twin_route import scanner_twin_datasets
from spectramr.data.plane_spec.scanner_twin_options import scanner_twin_defects
from spectramr.data.plane_spec.scanner_twin_scale import scale_record


def _data(axis: int = -2, own: int | None = None, real: Any = "none", **mixed: Any) -> Any:
    data: dict[str, Any] = {
        "dataset_type": "scanner_twin",
        "domain": {"output": "kspace"},
        "scanner_twin": {
            "matrix": 32, "n_coils": 2, "patients": ["brain/healthy"], "phase_encode_axis": axis,
            "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}}, "protocol_of": {"brain": ["t1w"]},
            "train_patients": 1, "probe_patients": 1, "heldout_patients": 1, "epoch_items": 1,
        },
    }  # fmt: skip
    if own is not None:
        data["acquisition"] = {"phase_encode_axis": own, "acquired_pe_lines": {"t1w": 32}}
    if real != "none":
        side: dict[str, Any] = {"dataset_type": "m4raw"}
        if real is not None:
            side["acquisition"] = {"phase_encode_axis": real, "acquired_pe_lines": {"T1": 195}}
        data["mixed"] = {"real_share": 0.5, "real": side, **mixed}
    return DataConfigSchema.model_validate(data)


@pytest.mark.parametrize("axis, own", [(-1, -2), (-2, -1)])
def test_the_block_s_own_declaration_must_agree(axis, own):
    [(key, _)] = scanner_twin_defects(_data(axis, own))
    assert key == "data.acquisition.phase_encode_axis"
    assert scanner_twin_defects(_data(axis, axis)) == scanner_twin_defects(_data(axis)) == []


@pytest.mark.parametrize("axis, real", [(-2, -1), (-1, -2), (-1, None)])
def test_a_mixed_run_with_two_line_axes_is_refused_unless_allowed(axis, real):
    [(key, message)] = scanner_twin_defects(_data(axis, real=real))
    assert key == "data.scanner_twin.phase_encode_axis"
    assert "data.mixed.allow_different_line_axes: true" in message
    assert scanner_twin_defects(_data(axis, real=real, allow_different_line_axes=True)) == []


def test_a_mixed_run_with_one_line_axis_is_served():
    assert scanner_twin_defects(_data(-1, real=-1)) == []


def test_the_default_keeps_the_evaluation_digest_and_the_option_changes_it(tmp_path):
    assert "phase_encode_axis" not in stated(_data(-2).scanner_twin)
    assert "line_pattern" not in str(stated(_data(-2).scanner_twin))
    assert stated(_data(-1).scanner_twin)["phase_encode_axis"] == -1
    (rows, _), (columns, _) = (
        scanner_twin_datasets(_data(axis), SeedPlan(master=7)) for axis in (-2, -1)
    )
    assert rows.evaluation_digest != columns.evaluation_digest
    columns.write_provenance(tmp_path)
    text = (tmp_path / "scanner_twin/provenance.json").read_text()
    assert '"phase_encode_axis": -1' in text and "seq_axes" in text
    rows.write_provenance(tmp_path)
    assert "axes" not in (tmp_path / "scanner_twin/provenance.json").read_text()


def _pair(**blocks: Any) -> Any:
    twin = {
        "matrix": 32, "patients": ["brain/healthy"], "protocol_of": {"brain": ["low"]},
        "protocols": {"low": {"tr_ms": 2000, "te_ms": 100}, "high": {"tr_ms": 4000, "te_ms": 80}},
        "target_scan": {"field_t": 3.0, "protocol_for": {"low": "high"}},
    }  # fmt: skip
    return DataConfigSchema.model_validate(
        {"dataset_type": "scanner_twin", "scanner_twin": twin} | blocks
    )


def test_a_target_scan_serves_images_at_its_own_scales():
    assert scanner_twin_defects(_pair()) == []
    [(key, message)] = scanner_twin_defects(_pair(domain={"output": "kspace"}))
    assert key == "data.domain.output" and "set data.domain.output: image" in message
    scaled = _pair(
        processing={"enable_kspace_normalization": True},
        acquisition={"phase_encode_axis": -2, "acquired_pe_lines": {"low": 32}},
    )
    messages = [m for _, m in scanner_twin_defects(scaled)]
    assert any("target_scan has its own scales" in m for m in messages)


def _beside_measured_pairs(**processing):
    real = {
        "dataset_type": "nifti_paired",
        "processing": {
            "normalization_type": "percentile", "normalization_kwargs": {"clamp": False}, "transforms": [{"name": "canonical_orientation"}],
            **processing,
        },
        "resample": {"enabled": True, "strategy": "isotropic", "target_spacing": [6.875, 6.875, 5]},
        "crop_or_pad": {"enabled": True, "target_shape": [32, 32, 28]},
        "sampling": {"patch_size": [32, 32, 1], "enable_slice_2d": True},
    }  # fmt: skip
    twin = _pair().scanner_twin.model_dump(exclude_unset=True) | {"fov_mm": {"brain": 220.0}}
    return _pair(scanner_twin=twin, mixed={"real_share": 0.5, "real": real})


@pytest.mark.parametrize(
    ("processing", "message"),
    [
        ({"normalization_type": "minmax", "normalization_kwargs": {}}, "normalization_type must be percentile"),
        ({"normalization_kwargs": {"clamp": False, "percentile": 0.9}}, "percentile must be 0.99"),
        ({"normalization_kwargs": {}}, "clamp must be false"),
    ],
)  # fmt: skip
def test_measured_pairs_of_another_scale_are_refused(processing, message):
    assert any(message in m for _, m in scanner_twin_defects(_beside_measured_pairs(**processing)))


def test_measured_pairs_of_images_need_no_line_axis():
    data = _beside_measured_pairs()
    assert not [m for _, m in scanner_twin_defects(data) if "must be" in m]
    assert not [d for d in scanner_twin_defects(data) if "phase_encode_axis" in d[0]]
    assert scale_record(data)["definition"].endswith("the 0.99 quantile of their own slice")
    assert scale_record(real_data_config(data))["definition"].endswith("0.99 quantile of their own volume")
