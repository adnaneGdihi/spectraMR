"""Planted: a context metric the items of a simulator arm cannot feed is refused at load, by name."""

from __future__ import annotations

from pathlib import Path

import pytest

from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_KINDS
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation import twin_metric_context
from spectramr.infrastructure.validation.config_health.results import FATAL_HEALTH_CHECKS
from spectramr.infrastructure.validation.config_health_checker import ConfigHealthChecker
from tests.utils.corpus import tracked_yamls

ARMS = Path("experiments/inprogress/scanner_twin")


def _arm(name: str, *metrics: str, **validation) -> TrainingSettings:
    arm = TrainingSettings.from_yaml(str(ARMS / f"scanner_twin_{name}.yaml"))
    scoring = arm.validation.scoring.model_copy(update={"compute": ["nmse", *metrics]})
    kept = arm.validation.model_copy(update={"scoring": scoring, **validation})
    return arm.model_copy(update={"validation": kept})


def _verdict(arm: TrainingSettings):
    return ConfigHealthChecker.__new__(ConfigHealthChecker).check_context_metrics_routed(arm)


REFUSED = [
    ("uniform", "rep_heldout_error", "heldout_a"),
    ("uniform", "rep_variance", "pred_alt"),
    ("uniform", "rep_cross_error", "alt_kspace"),
    ("uniform", "change_mdc", "change_sums"),
    ("uniform", "bold_activation_dice", "bold_activation"),
    ("uniform", "ndcr", "complex image"),
    ("uniform", "sense_psnr", "coil images in the target"),
    ("uniform", "band_input_cross_power_low", "coil images in the target"),
    ("uniform", "band_cross_power_low", "coil k-space"),
    ("uniform", "prp_snr", "reconstructor"),
    ("uniform", "monotone_remap_invariance", "batch_size: 1"),
    ("unrolled_uniform", "monotone_remap_invariance", "intensities"),
    ("unrolled_uniform", "acquired_bin_nrmse", "one layout"),
    ("motion_correction", "unacquired_bin_nrmse", "skipped lines"),
    ("contrast_pair", "ndcr", "of one scan"),
    ("volume_unet3d", "eta_null", "mask"),
    ("volume_unet3d", "monotone_remap_invariance", "a volume"),
    ("bold_motion_correction", "eta_null", "mask"),
    ("phase_contrast_velocity", "csoe", "y_kspace"),
    # Eight magnitude images read as four complex coils would return a number.
    ("cest_recon", "band_cross_power_low", "coil k-space"),
    ("cest_recon", "null_space_residual", "coil_maps of one scan"),
    ("maps_image", "ndcr", "itself"),
    ("cine_realtime", "ndcr", "of one scan"),
    ("course", "eta_null", "itself"),
    ("uniform", "saturation_asymmetry_error", "series_offsets_ppm"),
    ("mt_ratio", "saturation_mt_ratio_error", "one map (mt_ratio)"),
]


@pytest.mark.parametrize(("arm", "metric", "missing"), REFUSED)
def test_the_audit_names_the_metric_and_what_is_missing(arm, metric, missing) -> None:
    result = _verdict(_arm(arm, metric))
    assert not result.passed and result.severity == "error"
    assert metric in result.message and missing in result.message
    assert result.check_name in FATAL_HEALTH_CHECKS


def test_metrics_compute_is_read_as_the_scoring_block_is() -> None:
    arm = _arm("uniform")
    scoring = arm.validation.scoring.model_copy(update={"compute": None})
    arm = arm.model_copy(
        update={
            "validation": arm.validation.model_copy(update={"scoring": scoring}),
            "metrics": arm.metrics.model_copy(update={"compute": ["nmse", "rep_variance"]}),
        }
    )
    result = _verdict(arm)
    assert not result.passed and "metrics.compute" in result.message


@pytest.mark.parametrize(
    ("arm", "metrics"),
    [
        ("uniform", ("eta_null", "null_band_nrmse_inner", "acquired_bin_nrmse", "csoe")),
        ("unrolled_uniform", ("ndcr", "sense_psnr", "csoe", "band_input_cross_power_low")),
        ("motion_correction", ("eta_null", "acquired_bin_nrmse")),
        ("bold_motion_correction", ("bold_activation_dice", "bold_amplitude_error")),
        ("cest_recon", ("psnr", "saturation_asymmetry_error", "saturation_mt_ratio_error")),
        ("cest_unrolled", ("saturation_asymmetry_error",)),
    ],
)
def test_what_the_items_serve_is_accepted(arm, metrics) -> None:
    result = _verdict(_arm(arm, *metrics))
    assert result.passed, result.message


@pytest.mark.parametrize(
    ("offsets", "metric", "says"),
    [
        ((300.0, 3.5, 3.0), "saturation_asymmetry_error", "both sides"),
        ((300.0, 3.5, 3.0), "saturation_mt_ratio_error", None),
        ((10.0, -3.5, 3.5), "saturation_asymmetry_error", "a reference image 20 ppm"),
    ],
)
def test_the_offsets_must_define_the_effect(offsets, metric, says) -> None:
    arm = _arm("cest_unrolled", metric)
    twin = arm.data.scanner_twin
    scan = twin.saturation.scan.model_copy(update={"offsets_ppm": offsets})
    saturation = twin.saturation.model_copy(update={"scan": scan})
    twin = twin.model_copy(update={"saturation": saturation})
    result = _verdict(
        arm.model_copy(update={"data": arm.data.model_copy(update={"scanner_twin": twin})})
    )
    assert result.passed == (says is None) and (says is None or says in result.message)


def test_one_item_per_batch_can_be_run_again() -> None:
    arm = _arm("uniform", "monotone_remap_invariance")
    loader = arm.validation.loader.model_copy(update={"batch_size": 1})
    arm = arm.model_copy(
        update={"validation": arm.validation.model_copy(update={"loader": loader})}
    )
    assert _verdict(arm).passed


def test_only_single_scans_serve_a_measurement() -> None:
    served = {item for item in ITEM_KINDS if "y_kspace" in twin_metric_context._served(item)}
    assert served == {"scan"}


@pytest.mark.parametrize("path", tracked_yamls(ARMS), ids=lambda p: p.stem)
def test_every_shipped_arm_is_accepted(path) -> None:
    result = _verdict(TrainingSettings.from_yaml(str(path)))
    assert result.passed, result.message


def test_real_data_with_the_default_twin_block_is_not_judged_by_it():
    path = "experiments/inprogress/kspace_filling/experiment_11_kspace_cold_diffusion_gaussian.yaml"
    arm = TrainingSettings.from_yaml(path)
    assert arm.data.dataset_type == "m4raw" and arm.data.scanner_twin is not None
    assert _verdict(arm).passed


def test_bold_metrics_read_one_echo() -> None:
    arm = _arm("bold_motion_correction", "bold_activation_dice")
    twin = arm.data.scanner_twin
    functional = twin.functional.model_copy(update={"echo_times_ms": (30.0, 90.0)})
    twin = twin.model_copy(update={"functional": functional})
    result = _verdict(
        arm.model_copy(update={"data": arm.data.model_copy(update={"scanner_twin": twin})})
    )
    assert not result.passed and "echo_times_ms" in result.message
