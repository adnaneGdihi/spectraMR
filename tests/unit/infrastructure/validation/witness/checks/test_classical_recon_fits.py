"""Planted violations for the fit rules, read directly and through the witness's defect list."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.processing import DataProcessingConfigSchema
from spectramr.infrastructure.training.utils import domain_inference
from spectramr.infrastructure.validation.witness.checks import classical_recon_checks as crc
from spectramr.infrastructure.validation.witness.checks.classical_recon_fits import (
    fit_call_defects,
    fit_record_defects,
    fit_scoring_defects,
)
from tests.unit.infrastructure.validation.witness.checks.test_classical_recon_checks import (
    _FIT,
    _quantitative,
)


def test_a_fit_scored_voxel_by_voxel_has_no_defect() -> None:
    assert fit_scoring_defects(_quantitative(), _FIT) == []


def test_planted_target_maps_of_two_units() -> None:
    meta = {**_FIT, "outputs": [*_FIT["outputs"], ("r2star", "float32", "1/ms")]}
    [(key, message)] = fit_scoring_defects(_quantitative(targets=("t2", "r2star")), meta)
    assert key == "data.quantitative.target_maps" and "1/ms" in message


@pytest.mark.parametrize(
    ("plant", "key", "says"),
    [
        (lambda s: setattr(s.model, "out_channels", 2), "model.out_channels", "out_channels: 1"),
        (
            lambda s: setattr(s.validation.scoring, "output_transform", "sense_magnitude"),
            "validation.scoring.output_transform",
            "physical units",
        ),
        (
            lambda s: s.validation.scoring.compute.append("ssim"),
            "validation.scoring.compute",
            "ssim",
        ),
        (
            lambda s: s.losses.image_losses.append(SimpleNamespace(name="perceptual")),
            "losses.image_losses",
            "perceptual",
        ),
        (
            lambda s: s.losses.kspace_losses.append(SimpleNamespace(name="l1")),
            "losses.kspace_losses",
            "real maps",
        ),
        (
            lambda s: s.losses.complex_losses.append(SimpleNamespace(name="l1")),
            "losses.complex_losses",
            "real maps",
        ),
        (
            lambda s: (
                setattr(s.validation.scoring, "compute", None),
                setattr(s, "metrics", SimpleNamespace(compute=["mae", "ssim"])),
            ),
            "metrics.compute",
            "ssim",
        ),
    ],
)
def test_planted_a_fit_scored_with_what_failed_voxels_break(monkeypatch, plant, key, says) -> None:
    monkeypatch.setattr(domain_inference, "loader_serves_kspace", lambda settings: False)
    settings = _quantitative()
    plant(settings)
    [(found, message)] = crc.classical_recon_defects(settings, _FIT)
    assert found == key and says in message


_ANGLES = [2.0, 5.0, 10.0]


def _flip_angle_arm(
    method: str = "t1_vfa", *, angles=_ANGLES, images: int = 3, input_maps=(), tr=6.6, **params
):
    """``(settings, meta)`` of an arm over ``images`` flip angles, with the library's own row."""
    meta = pytest.importorskip("spectramr_io.solvers").solver_meta(method)
    settings = _quantitative(targets=("t1",))
    settings.model.in_channels = images
    settings.model.model_kwargs = {"solver_params": params}
    settings.data.quantitative.input_maps = list(input_maps)
    scan = settings.data.acquisition_metadata
    scan.enabled, scan.defaults = True, {"FA": angles, "TR": tr}
    return settings, meta


@pytest.mark.parametrize("method", ["t1_vfa", "t1_vfa_lm"])
@pytest.mark.parametrize("input_maps", [(), ("b1",)])
def test_the_library_accepts_a_consistent_flip_angle_arm(method, input_maps) -> None:
    assert fit_call_defects(*_flip_angle_arm(method, input_maps=input_maps)) == []


@pytest.mark.parametrize(
    "planted",
    [
        {"images": 4},
        {"angles": [5.0, 5.0, 5.0]},
        {"angles": [0.0, 5.0, 10.0]},
        {"tr": -1.0},
        {"tr": 0.0066},
        {"angles": [0.03, 0.09, 0.17]},
        {"unknown_parameter": 1.0},
    ],
)
def test_planted_a_call_the_library_refuses_is_refused_at_load_time(planted) -> None:
    settings, meta = _flip_angle_arm(**planted)
    [(key, message)] = fit_call_defects(settings, meta)
    assert "model.in_channels" in key and "acquisition_metadata" in key and "Check" in message


def test_planted_the_echo_count_is_checked_on_the_same_route() -> None:
    settings, _ = _flip_angle_arm(images=3)
    meta = pytest.importorskip("spectramr_io.solvers").solver_meta("t2_loglin")
    settings.model.model_kwargs = {}
    settings.data.acquisition_metadata.defaults = {"TE": [10.0, 20.0]}
    [(key, _)] = fit_call_defects(settings, meta)
    assert "TE" in key


@pytest.mark.parametrize("method", ["t2_loglin", "b1_dam"])
def test_planted_an_input_map_the_method_does_not_read(method) -> None:
    settings, meta = _flip_angle_arm(method, input_maps=("b1",))
    [(key, message)] = fit_call_defects(settings, meta)
    assert key == "data.quantitative.input_maps" and "does not read" in message


def test_planted_a_double_angle_arm_with_three_images() -> None:
    settings, meta = _flip_angle_arm("b1_dam", angles=[60.0, 120.0], images=3, noise_sigma=1.0)
    [(key, _)] = fit_call_defects(settings, meta)
    assert "model.in_channels" in key
    settings.model.in_channels = 2
    assert fit_call_defects(settings, meta) == []
    settings.data.acquisition_metadata.defaults["FA"] = [60.0, 90.0]
    [(_, message)] = fit_call_defects(settings, meta)
    assert "[60.0, 120.0], got [60.0, 90.0]" in message


@pytest.mark.parametrize(
    "planted",
    [
        {"normalization_type": "standard"},
        {"enable_image_normalization": True},
        {"enable_image_rescale": True},
    ],
)
def test_planted_images_normalized_before_a_fit(planted) -> None:
    settings = _quantitative()
    settings.data.processing = DataProcessingConfigSchema(**planted)
    [(key, message)] = fit_scoring_defects(settings, _FIT)
    assert key == "data.processing.normalization_type" and "none" in message


def test_an_arm_whose_b_values_only_the_records_know_is_not_tried() -> None:
    settings, _ = _flip_angle_arm()
    meta = pytest.importorskip("spectramr_io.solvers").solver_meta("adc_loglin")
    settings.data.acquisition_metadata = SimpleNamespace(
        enabled=True, source="bids_json", fields=["b_value"], defaults={}
    )
    assert fit_call_defects(settings, meta) == []


def test_planted_an_input_map_beside_a_model_that_reads_none() -> None:
    settings, _ = _flip_angle_arm(input_maps=("b1",))
    settings.model.model_type = "unet"
    verdict = crc.classical_recon_requirements_met(SimpleNamespace(settings=settings))
    assert not verdict.passed and "unet reads no input map" in verdict.message


def test_planted_a_manifest_that_lists_the_angles_in_another_order(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(domain_inference, "loader_serves_kspace", lambda settings: False)
    settings, meta = _flip_angle_arm()
    settings.workflow.regime = SimpleNamespace(value="mri_quantitative")
    path = tmp_path / "m.json"
    record = {"subject_id": "s", "input_paths": ["a"], "map_paths": {"t1": "t"}}
    settings.data.source = SimpleNamespace(index_path=str(path))
    assert fit_record_defects(settings) == []  # the manifest is not here
    path.write_text(json.dumps([{**record, "flip_angle_deg": _ANGLES}]))
    assert crc.classical_recon_defects(settings, meta) == []
    path.write_text(json.dumps([{**record, "flip_angle_deg": _ANGLES[::-1]}]))
    [(key, message)] = crc.classical_recon_defects(settings, meta)
    assert key == "data.acquisition_metadata.defaults" and "flip_angle_deg" in message
