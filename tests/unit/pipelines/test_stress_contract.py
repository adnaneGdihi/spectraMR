"""The data block a model is fed, from the two arm families the twin can serve."""

from pathlib import Path
from typing import Any

import pytest

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.config.schemas.stress_test import StressSpecSchema
from spectramr.config.settings import TrainingSettings
from spectramr.data.plane_spec.scanner_twin_options import scanner_twin_defects
from spectramr.pipelines.stress_contract import StressRefusedError, derived_block, seen, trained_on

ARMS = Path("experiments/inprogress/scanner_twin")
AXES = {"field": {"low": {"scanner": {"field_t": 0.3}}}}
REAL: dict[str, Any] = {
    "patients": ["brain/healthy"],
    "nominal": {
        "scanner": {
            "field_t": 0.3, "snr0": {"brain": 6.0}, "snr0_field_t": 0.3,
            "acceleration": 2.0, "center_fraction": 0.094,
        },
        "protocols": {"t1w": {"tr_ms": 500, "te_ms": 18.4}, "t2w": {"tr_ms": 5500, "te_ms": 128}},
    },
}  # fmt: skip


def _arm(name):
    return TrainingSettings.from_yaml(str(ARMS / f"{name}.yaml"))


def _spec(**kw):
    return StressSpecSchema.model_validate({"axes": AXES, "heldout_patients": 2} | kw)


def _served(block):
    data = DataConfigSchema.model_validate(block)
    assert not scanner_twin_defects(data)
    return data


def test_a_simulator_arm_keeps_its_data_block_and_changes_the_scanner_only():
    arm = _arm("scanner_twin_uniform")
    nominal = _served(derived_block(arm, _spec(), {}))
    low = _served(derived_block(arm, _spec(), AXES["field"]["low"]))
    assert nominal.scanner_twin.matrix == arm.data.scanner_twin.matrix
    assert nominal.scanner_twin.protocols == arm.data.scanner_twin.protocols
    assert low.scanner_twin.field_t == 0.3
    flags = seen(trained_on(arm), nominal.scanner_twin)
    assert all(flags.values()), flags
    away = seen(trained_on(arm), low.scanner_twin)
    assert not away["seen_field"] and away["seen_sequence"] and away["seen_noise"]
    drifted = derived_block(arm, _spec(), {"scanner": {"b0_hz_max": 150.0}})
    assert not seen(trained_on(arm), _served(drifted).scanner_twin)["seen_error"]
    late = derived_block(arm, _spec(), {"scanner": {"receive": {"echo": {"shift": [2, 0, 0]}}}})
    flags = seen(trained_on(arm), _served(late).scanner_twin)
    assert not flags["seen_error"] and flags["seen_noise"]


def test_an_m4raw_arm_keeps_its_scale_coils_and_phase_axis():
    arm = _arm("scanner_twin_curve_m4raw")
    data = _served(derived_block(arm, _spec(**REAL), {}))
    assert data.scanner_twin.matrix == 256 and data.scanner_twin.n_coils == 4
    assert data.domain.output.serves_kspace and data.acquisition.phase_encode_axis == -1
    assert data.processing.kspace_percentile == arm.data.processing.kspace_percentile
    assert not data.processing.transforms
    flags = seen(trained_on(arm), data.scanner_twin)
    assert flags["seen_field"] and flags["seen_sampling"]
    assert not flags["seen_scanner"] and not flags["seen_sequence"] and not flags["seen_error"]


def test_an_m4raw_arm_may_be_fed_the_lines_and_maps_of_its_scans():
    nominal = REAL["nominal"]
    short = {n: p | {"acquired_lines": 195} for n, p in nominal["protocols"].items()}
    scanner = nominal["scanner"] | {"coils": {"map_phase": "first_coil", "maps": "espirit"}}
    real = REAL | {"nominal": {"scanner": scanner, "protocols": short}}
    data = _served(derived_block(_arm("scanner_twin_curve_m4raw"), _spec(**real), {}))
    assert set(data.acquisition.acquired_pe_lines.values()) == {195}
    assert {s.coils.maps for s in data.scanner_twin.scanners.values()} == {"espirit"}


def test_what_the_simulator_cannot_feed_is_refused_by_name():
    arm = _arm("scanner_twin_curve_m4raw")
    with pytest.raises(StressRefusedError, match="needs patients"):
        derived_block(arm, _spec(), {})
    whitened = arm.data.coils.whitening.model_copy(update={"enabled": True})
    coils = arm.data.coils.model_copy(update={"whitening": whitened})
    bad = arm.model_copy(update={"data": arm.data.model_copy(update={"coils": coils})})
    with pytest.raises(StressRefusedError, match=r"scanner_twin_curve_m4raw.*whitens"):
        derived_block(bad, _spec(**REAL), {})
    coils = arm.data.coils.model_copy(update={"processing_mode": "svd"})
    bad = arm.model_copy(update={"data": arm.data.model_copy(update={"coils": coils})})
    with pytest.raises(StressRefusedError, match="compresses or combines"):
        derived_block(bad, _spec(**REAL), {})
    other = arm.model_copy(update={"data": arm.data.model_copy(update={"dataset_type": "kspace"})})
    with pytest.raises(StressRefusedError, match="not 'kspace'"):
        derived_block(other, _spec(**REAL), {})


def test_an_m4raw_arm_gets_its_axis_its_lattice_and_estimated_map_phase():
    data = _served(derived_block(_arm("scanner_twin_curve_m4raw"), _spec(**REAL), {}))
    row = data.scanner_twin.scanners["stress"]
    assert data.scanner_twin.phase_encode_axis == -1
    assert row.line_pattern == "equispaced" and row.coils.map_phase == "first_coil"
    assert (row.acceleration, row.center_fraction) == (2.0, 0.094)


def test_an_m4raw_arm_takes_the_measured_settings_from_the_arm_that_states_them():
    spec = _spec(patients=["brain/healthy"])
    ref = _arm("scanner_twin_curve_real0")
    data = _served(derived_block(_arm("scanner_twin_curve_m4raw"), spec, {}, ref))
    row = data.scanner_twin.scanners["stress"]
    stated = ref.data.scanner_twin.scanners["nominal"]
    assert (row.coils.maps, row.coils.maps_acs_lines) == ("espirit", 24)
    assert row.coils.noise_covariance == stated.coils.noise_covariance
    assert (
        row.snr0 == stated.snr0 and data.scanner_twin.protocols == ref.data.scanner_twin.protocols
    )
    assert set(data.acquisition.acquired_pe_lines.values()) == {195}
    with pytest.raises(StressRefusedError, match="measured-data arm"):
        derived_block(ref, _spec(), {}, ref)


def test_a_mapping_network_is_fed_sessions_and_another_kind_is_refused():
    arm = _arm("scanner_twin_universal")
    twin = _served(derived_block(arm, _spec(), {})).scanner_twin
    assert (twin.item, twin.hidden_lesions) == ("session", "report")
    none = arm.model_copy(
        update={"training": arm.training.model_copy(update={"multi_parameter": None})}
    )
    with pytest.raises(StressRefusedError, match=r"scanner_twin_universal.*'session'"):
        derived_block(none, _spec(), {})


def _with_mask(arm, **kwargs):
    mask = next(t for t in arm.data.processing.transforms if t.name == "complementary_rep_masking")
    kept = {k: v for k, v in mask.kwargs.items() if k != "pattern"}
    made = mask.model_copy(update={"kwargs": kept | kwargs})
    processing = arm.data.processing.model_copy(update={"transforms": [made]})
    return arm.model_copy(update={"data": arm.data.model_copy(update={"processing": processing})})


@pytest.mark.parametrize("kwargs", [{}, {"pattern": "cartesian_1d"}])
def test_the_masks_random_lines_are_the_simulators_random_lines(kwargs):
    arm = _with_mask(_arm("scanner_twin_curve_m4raw"), **kwargs)
    data = _served(derived_block(arm, _spec(**REAL), {}))
    assert data.scanner_twin.scanners["stress"].line_pattern == "random"
    assert seen(trained_on(arm), data.scanner_twin)["seen_sampling"]


def test_a_two_dimensional_mask_is_refused_by_name():
    arm = _with_mask(_arm("scanner_twin_curve_m4raw"), pattern="poisson_disk")
    with pytest.raises(StressRefusedError, match="poisson"):
        derived_block(arm, _spec(**REAL), {})


def test_a_level_without_effect_on_the_arm_is_refused_by_name():
    arm, other = _arm("scanner_twin_uniform"), {"scanner": {"snr0": {"abdomen": 4.0}}}
    assert "abdomen" not in {p.split("/")[0] for p in arm.data.scanner_twin.patients}
    with pytest.raises(StressRefusedError, match=r"a level sets \['scanner.snr0.abdomen'\].*scans \['"):
        derived_block(arm, _spec(), other)
    with pytest.raises(StressRefusedError, match=r"nominal sets \['scanner.snr0.abdomen'\]"):
        derived_block(arm, _spec(nominal=other), {})
