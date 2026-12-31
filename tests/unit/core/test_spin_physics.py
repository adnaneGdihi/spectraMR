"""``data.scanner_twin.spin_physics`` in the library's terms. All data is SIMULATED."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("spectramr_io.spin_physics", reason="needs a spectramr_io with spin physics")

from spectramr_io.patient_twin import PatientSpec, render_patient
from spectramr_io.scanner_errors import Motion

from spectramr.config.schemas.data.scanner_twin_spin import ScannerTwinSpinPhysicsSchema
from spectramr.core import spin_physics as spins


@pytest.fixture(scope="module")
def maps():
    return render_patient(
        PatientSpec("brain", "healthy", 3), matrix=32, fov_mm=(224.0, 224.0), field_t=3.0
    )


@pytest.mark.parametrize("kind", ["exchange", "fibres", "perfused", "tensor"])
def test_each_kind_gives_pools_of_the_layer(maps, kind):
    given = {"kind": kind} | ({"solutes": ["amide"]} if kind == "exchange" else {})
    pools = spins.pools_for(maps, ScannerTwinSpinPhysicsSchema(pools=given).pools)
    assert pools is not None and spins.physics(pools=pools).active()
    assert spins.pools_for(maps, None) is None


def test_the_settings_of_the_fibres_reach_the_library(maps):
    row = ScannerTwinSpinPhysicsSchema(
        pools={"kind": "fibres", "residence_ms": 300, "dispersion": 0.1, "t2_ms": [90, 60]}
    )
    record = spins.pools_for(maps, row.pools).record
    assert (record["residence_ms"], record["dispersion"], record["t2_ms"]) == (300, 0.1, (90, 60))


@pytest.mark.parametrize(("kind", "before"), [("pseudo_continuous", 3.3), ("pulsed", 1.5)])
def test_blood_is_labelled_before_each_excitation(maps, kind, before):
    row = ScannerTwinSpinPhysicsSchema(labelled_blood={"kind": kind, "cbf": 60.0}).labelled_blood
    protocol = SimpleNamespace(asl="control", asl_delay_s=1.5, asl_label_s=1.8)
    label = spins.label_of(maps, row, protocol, (4.0, 9.0))
    np.testing.assert_allclose(label.starts_s, (4.0 - before, 9.0 - before))
    assert label.control and float(label.cbf.max()) == 60.0


def test_tissue_without_flow_needs_no_arrival_time():
    belly = render_patient(
        PatientSpec("abdomen", "healthy", 3), matrix=32, fov_mm=(380.0, 380.0), field_t=3.0
    )
    given = {"kind": "pulsed", "transit_s": {"liver": 1.0}}
    row = ScannerTwinSpinPhysicsSchema(labelled_blood=given).labelled_blood
    protocol = SimpleNamespace(asl="label", asl_delay_s=1.5, asl_label_s=1.8)
    flows = dict.fromkeys(belly.label_names, 0.0) | {"liver": 100.0}
    label = spins.label_of(belly, row, protocol, (4.0,), cbf=flows)
    assert float(label.cbf.max()) == 100.0 and float(label.cbf.min()) == 0.0


def test_a_path_goes_through_every_pose():
    motion = Motion(np.array([[0.0, 0, 0], [2.0, 0, 1]]), np.zeros((2, 3)))
    path = spins.path_of(motion, (0.1, 0.2))
    np.testing.assert_allclose(path.translation_mm, motion.translation_mm)
    assert path.times_s == (0.1, 0.2)


def test_a_history_takes_its_accuracy():
    row = ScannerTwinSpinPhysicsSchema(blood_history={"bins": 9, "reach_ms": 50}).blood_history
    history = spins.history_of(row)
    assert (history.bins, history.velocities, history.reach_ms) == (9, 32, 50)
