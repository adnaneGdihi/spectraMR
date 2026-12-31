"""The spread of the tissue values and classes of several diseases. SIMULATED."""

from dataclasses import fields

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs spectramr_io")

from spectramr_io.patient_twin import PatientSpec

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_disease import (
    class_row,
    further_diseases,
    with_patient_options,
)
from spectramr.data.plane.datasets._scanner_twin_draws import drawn_view
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_record import optional_facts
from tests.unit.data.plane.datasets._twin_items import twin_scanner

HAVE_PATIENT_CONTROLS = {"tissue_cv", "also"} <= {f.name for f in fields(PatientSpec)}
needs_controls = pytest.mark.skipif(not HAVE_PATIENT_CONTROLS, reason="older spectramr_io")
COMBINED = "brain/stroke/acute+tumour"


def _config(patients=("brain/tumour",), **knobs):
    return ScannerTwinConfigSchema(
        matrix=64,
        patients=list(patients),
        protocols={"p": {"tr_ms": 500, "te_ms": 20}},
        protocol_of={"brain": ["p"]},
        **knobs,
    )


def _item(config, patient_class, seed=3):
    scanner = TwinScanner(config, serves_kspace=False)
    return scanner.build(
        "p", preset=next(iter(config.scanners)), patient_class=patient_class,
        patient_seed=seed, item_seed=5, coil_seed=1,
    )  # fmt: skip


def test_a_class_names_every_disease():
    assert class_row(COMBINED) == ("brain", "stroke", "acute")
    assert further_diseases(COMBINED) == [("tumour", None)]


@pytest.mark.parametrize(
    "patients,knobs,match",
    [
        (("brain/tumour+",), {}, "pathology"),
        (("brain/tumour",), {"tissue_cv": 0.6}, "tissue_cv"),
        (("brain/tumour+multiple_sclerosis",), {"physiology": {}}, "several diseases|physiology"),
    ],
)
def test_what_is_not_simulated_is_refused(patients, knobs, match):
    with pytest.raises(ValueError, match=match):
        _config(patients, **knobs)


def test_a_further_disease_the_library_does_not_list_is_refused():
    with pytest.raises(ValueError, match="further disease"):
        TwinScanner(_config(("brain/tumour+healthy",)), serves_kspace=False)


def test_a_healthy_patient_has_no_further_disease():
    with pytest.raises(ValueError, match="healthy patient"):
        TwinScanner(_config(("brain/healthy+tumour",)), serves_kspace=False)


@needs_controls
@pytest.mark.parametrize(
    "patients,knobs",
    [
        (("brain/healthy",), {"tissue_cv": 0.4}),  # CSF: T2 above T1 at the extremes
        (("brain/tumour+tumour",), {}),
    ],
)
def test_what_the_library_refuses_is_refused_before_any_scan(patients, knobs):
    with pytest.raises(ValueError, match="cannot be rendered"):
        TwinScanner(_config(patients, **knobs), serves_kspace=False)


@needs_controls
def test_provenance_names_the_options_in_use():
    config = _config((COMBINED,), tissue_cv=(0.05, 0.05, 0.02, 0.1))
    facts = optional_facts(config, TwinScanner(config, serves_kspace=False))
    assert facts["tissue_cv"] == (0.05, 0.05, 0.02, 0.1)
    assert facts["several_diseases"] == {COMBINED: [("stroke", "acute"), ("tumour", None)]}
    plain = _config()
    assert optional_facts(plain, TwinScanner(plain, serves_kspace=False)) == {}


def test_an_unset_spread_passes_the_spec_unchanged():
    spec = PatientSpec("brain", "tumour", 3)
    assert with_patient_options(_config(), spec, "brain/tumour") is spec


@needs_controls
def test_the_spread_reaches_the_rendered_patient():
    wide, plain = _config(("brain/healthy",), tissue_cv=0.15), _config(("brain/healthy",))
    a, b = (_item(c, "brain/healthy")["target"] for c in (wide, plain))
    assert not torch.equal(a, b) and not _item(wide, "brain/healthy")["lesion_mask"].any()


def test_the_height_reaches_the_slices_off_the_reference_and_provenance():
    draw = {"slice_z_mm": (39.0, 41.0)}
    tall = _config(("brain/healthy",), patients_draw=draw, head_height_cv=0.05)
    plain = _config(("brain/healthy",), patients_draw=draw)
    a, b = (_item(c, "brain/healthy")["target"] for c in (tall, plain))
    assert not torch.equal(a, b)
    facts = optional_facts(tall, TwinScanner(tall, serves_kspace=False))
    assert facts["head_height_cv"]["cv"] == 0.05
    assert with_patient_options(tall, PatientSpec("knee", "healthy", 1)).head_height_cv is None


@needs_controls
def test_a_patient_of_two_diseases_shows_both():
    both = _item(_config((COMBINED,)), COMBINED)["lesion_mask"]
    one = _item(_config(("brain/stroke/acute",)), "brain/stroke/acute")["lesion_mask"]
    assert both.sum() > one.sum() > 0


@pytest.mark.parametrize(
    ("patient", "changes"),
    [
        ("brain/haemorrhage/late_subacute", "lesion"),
        ("brain/white_matter_disease", "lesion"),
        ("brain/dementia/temporal", "tissue"),
    ],
)
def test_severity_enlarges_what_a_disease_changes(patient, changes):
    def size(severity):
        draw = {"severity": (severity - 0.01, severity)}
        kwargs = {"matrix": 128, "patients_draw": draw}
        scanner = twin_scanner(patient, **kwargs)
        view, _ = drawn_view(scanner, patient, "a", 5, 1)
        maps = view.render(patient, 3)
        # A brain that lost tissue has more fluid in its place.
        fluid = [maps.label_names.index(n) for n in ("csf", "ventricle") if n in maps.label_names]
        return maps.lesion.sum() if changes == "lesion" else torch.isin(
            maps.labels, torch.tensor(fluid, dtype=maps.labels.dtype)).sum()  # fmt: skip

    assert size(0.95) > size(0.3) > 0
