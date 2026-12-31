"""The patient at each image of ``item: tracer``. All data is SIMULATED."""

import numpy as np
import pytest

pytest.importorskip("spectramr_io.perfusion_kinetics", reason="needs a spectramr_io with a bolus")

from spectramr_io.patient_twin import PatientSpec, render_patient

from spectramr.config.schemas.data.scanner_twin_tracer import (
    ScannerTwinBolusSchema,
    ScannerTwinDelaysSchema,
)
from spectramr.core.tracer_series import tracer_series


@pytest.fixture(scope="module")
def maps():
    return render_patient(
        PatientSpec("brain", "healthy", 3), matrix=32, fov_mm=(224.0, 224.0), field_t=3.0
    )


def test_a_bolus_changes_the_tissue_only_once_it_arrives(maps):
    row = ScannerTwinBolusSchema(kind="bolus", start_s=5.0, cbf={"white_matter": 25.0})
    made = tracer_series(maps, row, (0.0, 4.0, 10.0))
    assert made.objects[0] is maps and made.objects[1] is maps
    assert (made.objects[2].t2_ms < maps.t2_ms).any()
    assert made.objects[2].r2_prime
    assert made.courses["arterial_mmol_l"][:2].max() == 0 < made.courses["arterial_mmol_l"][2]
    white = maps.labels == maps.label_names.index("white_matter")
    assert float(made.truths["cbf"][white].max()) == 25.0
    assert set(made.truths) == {"cbf", "cbv", "mtt_s", "arrival_s"}


def test_labelled_blood_gives_a_control_and_a_label_per_delay(maps):
    row = ScannerTwinDelaysSchema(
        kind="labelled_blood", delays_s=(0.5, 2.0), arrival_s={"white_matter": 1.7}
    )
    made = tracer_series(maps, row, ())
    np.testing.assert_array_equal(made.courses["labelled"], [0, 1, 0, 1])
    np.testing.assert_array_equal(made.courses["times_s"], [0.5, 0.5, 2.0, 2.0])
    control, label = made.objects[2:]
    assert (label.pd <= control.pd).all() and (label.pd < control.pd).any()
    assert set(made.truths) == {"cbf", "arrival_s"}
