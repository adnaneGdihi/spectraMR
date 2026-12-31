import math

import pytest

from spectramr.infrastructure.reporting.stress_test import _metrics, by_patient, stress_rows


def _cases(*values):
    return {f"x/sim-heldout-brain.healthy-{i // 2}-t{i % 2}/0": v for i, v in enumerate(values)}


def test_protocols_of_a_patient_are_averaged_and_a_foreign_case_is_refused():
    assert by_patient(_cases(1.0, 3.0, 5.0, 5.0)) == {
        "sim-heldout-brain.healthy-0": 2.0,
        "sim-heldout-brain.healthy-1": 5.0,
    }
    with pytest.raises(ValueError, match="no simulated patient"):
        by_patient({"file_1": 0.0})


def test_an_identity_model_has_zero_paired_difference_to_zero_filled():
    nominal = {"nmse": _cases(1.0, 1.0, 2.0, 2.0)}
    harder = {"nmse": _cases(2.0, 2.0, 4.0, 4.0)}
    scores = {
        name: {"model": m | {"zf_nmse": m["nmse"]}, "sense": {"nmse": _cases(0.0, 0.0, 0.0, 0.0)}}
        for name, m in (("nominal", nominal), ("harder", harder))
    }
    rows = {(r["condition"], r["method"]): r for r in stress_rows(scores, ["nmse"], "nominal")}
    model = rows["harder", "model"]
    assert model["mean"] == 3.0 and model["minus_zero_filled_mean"] == 0.0
    assert model["minus_zero_filled_std"] == 0.0 and model["minus_sense_mean"] == 3.0
    assert model["vs_nominal_mean"] == 1.5 and model["vs_nominal_std"] == pytest.approx(
        math.sqrt(0.5)
    )
    assert rows["nominal", "zero_filled"]["vs_nominal_mean"] == 0.0


def test_rows_of_other_patients_are_not_paired():
    scores = {
        "nominal": {"model": {"nmse": _cases(1.0, 1.0)}},
        "other": {"model": {"nmse": _cases(1.0, 1.0, 1.0)}},
    }
    with pytest.raises(ValueError, match="patients differ"):
        stress_rows(scores, ["nmse"], "nominal")


def test_a_mapping_passs_classical_fit_is_a_reference_row_not_a_metric():
    model = {"val_t1_error": _cases(1.0, 1.0), "val_fit_t1_error": _cases(3.0, 3.0)}
    rows = stress_rows({"nominal": {"model": model}}, ["val_t1_error"], "nominal")
    found = {r["method"]: r for r in rows}
    assert found["classical_fit"]["mean"] == 3.0
    assert found["model"]["minus_classical_fit_mean"] == -2.0
    assert _metrics({"nominal": {"model": model}}) == ["val_t1_error"]
