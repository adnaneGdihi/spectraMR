"""Finer structures, age and sex of a simulated patient, and its healthy twin."""

from itertools import combinations
from types import SimpleNamespace

import pytest
import torch
from spectramr_io import lung_breath, patient_twin
from spectramr_io.demographics import Demographics, options_of
from spectramr_io.disease_interaction import check_interaction
from spectramr_io.patient_volume import render_volume

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_kinds import ITEM_OPTIONS
from spectramr.config.schemas.data.scanner_twin_patient_options import (
    _HEIGHTS_MM,
    _LESIONS_MM,
    AGED,
    BREATHED,
    rule_holds,
)
from spectramr.data.plane.datasets._scanner_twin_body import healthy_twin, spec_of
from spectramr.data.plane.datasets._scanner_twin_disease import (
    healthy_spec,
    patient_facts,
    require_patient_options,
    small_record,
)
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_structure import require_structure
from tests.unit.data.plane.datasets._twin_items import KINDS, twin_config, twin_item, twin_scanner

PROTOCOLS = {
    "se": {"tr_ms": 600, "te_ms": 15},
    "gre": {"family": "gradient_echo", "tr_ms": 8.0, "te_ms": 3.0, "flip_deg": 12, "dwell_us": 8.0},
}


def _scanner(patient, *, matrix=128, **knobs):
    anatomy = patient.split("/")[0]
    config = ScannerTwinConfigSchema(
        patients=[patient], matrix=matrix, protocols=PROTOCOLS,
        protocol_of={anatomy: list(PROTOCOLS)}, **knobs,
    )  # fmt: skip
    return TwinScanner(config, serves_kspace=False)


@pytest.mark.parametrize(
    ("patient", "matrix"),
    [("breast/breast_cancer", 128), ("lumbar_spine/disc_degeneration", 208), ("neck/healthy", 128),
     ("shoulder/cuff_tear", 160), ("fetus/healthy", 128)],
)  # fmt: skip
def test_a_new_anatomy_is_rendered_with_its_lesion(patient, matrix):
    maps = _scanner(patient, matrix=matrix).render(patient, 5)
    assert maps.slice_mm == ANATOMIES[patient.split("/")[0]].slice_mm
    assert bool((maps.lesion > 0).any()) == (not patient.endswith("healthy"))


def test_every_disease_keeps_its_structure_in_the_healthy_twin():
    """The library draws the structure a disease lies in; a twin without it differs everywhere."""
    for anatomy, pathology, stage in patient_twin.list_patients():
        spec = patient_twin.PatientSpec(anatomy, pathology, 1, stage=stage)
        ill, well = (small_record(s) for s in (spec, healthy_spec(spec)))
        assert ill.get("details") == well.get("details"), pathology


def test_a_torn_ligament_differs_from_its_twin_in_the_tear_alone():
    scanner = _scanner("knee/ligament_tear/complete", matrix=160)
    maps = scanner.render("knee/ligament_tear/complete", 5)
    changed = maps.t2_ms != healthy_twin(maps, config=scanner.config).t2_ms
    assert changed.any() and not (changed & (maps.lesion <= 0)).any()


def test_age_and_sex_are_drawn_per_patient_and_survive_the_twin():
    options = {"details": ["gyri"], "age_years": [60, 85]}
    scanner = _scanner("brain/tumour", patient_options=options)
    require_patient_options(scanner)
    records = [scanner.render("brain/tumour", seed).record for seed in range(8)]
    people = [r["demographics"] for r in records]
    assert len({p["age_years"] for p in people}) == 8 and {p["sex"] for p in people} == {
        "male",
        "female",
    }
    assert all(60 <= p["age_years"] <= 85 for p in people) and records[0]["details"] == ["gyri"]
    maps = scanner.render("brain/tumour", 3)
    # The field of the patient's gas asks without a config: the head must still be the one rendered.
    for config in (None, scanner.config):
        spec = spec_of(maps, config, healthy=True)[0]
        assert spec.demographics.age == people[3]["age_years"]
        assert spec.details == ("gyri",)
    assert patient_facts(scanner.config)["patient_options"]["age_years"] == [60.0, 85.0]


def test_a_tumour_moves_the_other_lesions_only_when_asked():
    patient = "brain/tumour+multiple_sclerosis"
    plain = _scanner(patient).render(patient, 5)
    combined = _scanner(patient, patient_options={"interaction": "combined"}).render(patient, 5)
    assert not torch.equal(plain.labels, combined.labels)


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"details": ["ligaments"]}, "ligaments.*sinuses"),
        ({"tissue_scale": {"bone_marow": [1, 1, 1, 1]}}, "bone_marow"),
        ({"age_years": [30, 95]}, "85"),
    ],
)
def test_what_the_library_does_not_hold_stops_the_run(options, match):
    with pytest.raises(ValueError, match=match):
        require_patient_options(_scanner("brain/healthy", patient_options=options))


@pytest.mark.parametrize(
    ("patient", "options"),
    [
        ("brain/healthy", {"details": ["gyri"]}),
        ("knee/healthy", {"details": ["ligaments"]}),
        ("knee/healthy", {"details": ["patellar_cartilage"]}),
        ("abdomen/healthy", {"details": ["pancreas"]}),
        ("brain/healthy", {"age_years": [80, 85]}),
    ],
)
def test_an_option_changes_the_served_maps(patient, options):
    plain = _scanner(patient).render(patient, 5)
    assert not torch.equal(
        plain.t1_ms, _scanner(patient, patient_options=options).render(patient, 5).t1_ms
    )


@pytest.mark.parametrize("name", list(_HEIGHTS_MM))
def test_the_heights_refused_by_the_config_are_the_librarys(name):
    """Cuts through the body: the structure shows inside its row and nowhere else."""
    anatomy, low, high = _HEIGHTS_MM[name]
    count, step = {"brain": (25, 5.0), "heart": (61, 4.0), "fetus": (61, 4.0)}[anatomy]
    grid = {
        "slices": count,
        "slice_mm": step,
        "matrix": 192 if name == "valves" else 96,
        "fov_mm": ANATOMIES[anatomy].fov_mm,
        "field_t": 3.0,
        "oversample": 1,
    }
    for age in (None, 85.0, 1.0) if anatomy == "brain" else (None,):
        person = {} if age is None else {"demographics": Demographics(age, "female")}
        bare, drawn = (
            render_volume(
                patient_twin.PatientSpec(anatomy, "healthy", 1, details=d, **person), **grid
            )
            for d in ((), (name,))
        )
        shown = [
            step * (i - count // 2)
            for i, (a, b) in enumerate(zip(bare, drawn, strict=True))
            if not torch.equal(a.labels, b.labels)
        ]
        assert shown and low - step / 2 <= min(shown) and max(shown) <= high + step / 2


@pytest.mark.parametrize("patient", list(_LESIONS_MM))
def test_the_heights_of_these_diseases_are_the_librarys(patient):
    anatomy, name = patient.split("/")
    grid = {"slices": 41, "slice_mm": 3.0, "matrix": 144, "fov_mm": ANATOMIES[anatomy].fov_mm, "field_t": 3.0}
    shown = [
        maps.record["slice_z_mm"]
        for seed in range(6)
        for maps in render_volume(patient_twin.PatientSpec(anatomy, name, seed), **grid)
        if bool((maps.lesion > 0).any())
    ]
    low, high = _LESIONS_MM[patient]
    assert low - 1.5 <= min(shown) < min(shown) + 9 < max(shown) <= high + 1.5


def test_the_lungs_that_breathe_are_the_librarys():
    assert lung_breath.BREATHING == BREATHED


@pytest.mark.parametrize("anatomy", ["brain", "lumbar_spine", "abdomen"])
def test_the_diseases_that_act_on_each_other_are_the_librarys(anatomy):
    names = [n for a, n, _ in patient_twin.list_patients() if a == anatomy and n != "healthy"]
    for pair in combinations(sorted(set(names)), 2):
        labels = {n: patient_twin.LESION_LABELS.get(n, (n,)) for n in pair}
        try:
            check_interaction("combined", anatomy, labels)
        except ValueError:
            assert not rule_holds(anatomy, list(pair)), pair
        else:
            assert rule_holds(anatomy, list(pair)), pair


def test_the_audit_names_what_the_library_does_not_hold():
    from spectramr.data.plane.datasets._scanner_twin_preflight import unplayable_protocols

    config = ScannerTwinConfigSchema(
        patients=["brain/healthy"], patient_options={"details": ["sinusses"]}
    )
    assert any(
        "sinusses" in why for why in unplayable_protocols(SimpleNamespace(scanner_twin=config))
    )


def test_the_library_gives_these_anatomies_an_age():
    for anatomy in ANATOMIES:
        spec = patient_twin.PatientSpec(
            anatomy, "healthy", 0, demographics=Demographics(40, "male")
        )
        if anatomy in AGED:
            assert options_of(spec)
        else:
            with pytest.raises(ValueError, match="no source gives sizes"):
                options_of(spec)


@pytest.mark.parametrize("item", [k for k in KINDS if k in ITEM_OPTIONS["patient_options"].kinds])
def test_every_kind_serves_the_age_and_the_tissue_values_of_its_patient(item):
    patient = {"cine": "heart/healthy", "course": "brain/tumour"}.get(item, "brain/healthy")
    tissue = "myocardium" if item == "cine" else "white_matter"
    options = {"age_years": [60, 65], "tissue_scale": {tissue: [1.2, 1, 1, 1]}}
    plain, aged = twin_item(patient, item), twin_item(patient, item, patient_options=options)
    assert not torch.equal(plain["input"], aged["input"])


def test_the_tissue_factor_and_the_ageing_reach_the_maps():
    def white(options, seed=5):
        maps = twin_scanner("brain/healthy", patient_options=options).render("brain/healthy", seed)
        return maps, float(
            maps.t1_ms[maps.labels == maps.label_names.index("white_matter")].median()
        )

    old = {"age_years": [80, 80], "sex": "female"}
    same = white(old)[1]
    scaled, more = white(old | {"tissue_scale": {"white_matter": [1.5, 1, 1, 1]}})
    late, aged = white(old | {"ageing_per_decade": 0.1})
    assert more == pytest.approx(1.5 * same, rel=0.02) and aged > 1.1 * same
    # Rebuilt from the record alone, as the field of the gas does it.
    assert spec_of(scaled, healthy=True)[0].tissue_scale == (
        ("white_matter", (1.5, 1.0, 1.0, 1.0)),
    )
    assert spec_of(late, healthy=True)[0].demographics.ageing == 0.1


def test_lungs_change_the_scan_of_a_breathing_patient_alone():
    body = {"physiology": {"breathing": True, "heartbeat": False, "levels": 2}}
    plain, thin = (
        twin_scanner("heart/healthy", **body, **options)
        for options in ({}, {"patient_options": {"lungs": {"tidal_ml": 2000.0}}})
    )
    rest = [s.render("heart/healthy", 3) for s in (plain, thin)]
    assert torch.equal(rest[0].pd, rest[1].pd)
    spec = spec_of(rest[1], thin.config)[0]
    full = [patient_twin.render_patient(s, matrix=64, fov_mm=380.0, field_t=3.0, phase=(1.0, 0.0))
            for s in (spec, spec_of(rest[0], plain.config)[0])]  # fmt: skip
    lung = full[0].labels == full[0].label_names.index("lung")
    assert float(full[0].pd[lung].mean()) < 0.7 * float(full[1].pd[lung].mean())
    assert not torch.equal(twin_item(plain)["input"], twin_item(thin)["input"])
    assert patient_facts(thin.config)["patient_options"]["lungs"]["tidal_ml"] == 2000.0


@pytest.mark.parametrize(
    ("patient", "options", "match"),
    [
        ("heart/healthy", {"age_years": [10, 30]}, "20 to 70"),
        ("heart/dilated_cardiomyopathy", {"age_years": [30, 60]}, "cardiomyopathy"),
        ("prostate/healthy", {"age_years": [60, 70], "sex": "female"}, "sex='male'"),
    ],
)
def test_an_age_the_library_has_no_sizes_for_is_refused(patient, options, match):
    with pytest.raises(ValueError, match=match):
        require_structure(twin_config(patient, patient_options=options))


def test_a_prostate_is_that_of_a_man_unasked():
    scanner = twin_scanner("prostate/healthy", patient_options={"age_years": [60, 70]})
    assert {
        scanner.render("prostate/healthy", s).record["demographics"]["sex"] for s in range(6)
    } == {"male"}


@pytest.mark.parametrize(
    "patient",
    [
        "lumbar_spine/disc_degeneration+disc_herniation",
        "brain/haemorrhage/acute+multiple_sclerosis",
    ],
)
def test_the_rule_reaches_the_anatomies_the_library_has_it_for(patient):
    options = {"patient_options": {"interaction": "combined"}}
    maps = twin_scanner(patient, matrix=208, **options).render(patient, 5)
    assert "overlap_rule" in maps.record
