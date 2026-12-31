"""The thorax, the female pelvis and the diseases of the trunk in an item. SIMULATED."""

import json

import pytest
import torch

pytest.importorskip("spectramr_io.aorta_anatomy", reason="needs a spectramr_io with the thorax")

from spectramr_io import patient_twin

from spectramr.config.schemas.data.scanner_twin_anatomy import ANATOMIES
from spectramr.config.schemas.data.scanner_twin_generators import GENERATORS, accepted_generators
from spectramr.data.plane.datasets._scanner_twin_body import healthy_twin
from spectramr.data.plane.datasets._scanner_twin_disease import healthy_spec
from spectramr.data.plane.datasets._scanner_twin_draws import drawn_view
from tests.unit.data.plane.datasets._twin_items import (
    DEVICES,
    drawn_scanner,
    twin_item,
    twin_scanner,
)

#: Diseases drawn as a change of a whole organ, without a lesion mask.
WHOLE = {"splenomegaly"}
TRUNK = [
    f"{anatomy}/{name}"
    for anatomy, name, _ in patient_twin.list_patients()
    if anatomy in ("thorax", "female_pelvis", "abdomen", "prostate") and name != "healthy"
]
GROWN = [
    "abdomen/renal_cancer", "abdomen/pancreatic_cancer", "abdomen/liver_metastases",
    "female_pelvis/endometrial_cancer", "thorax/lung_nodule",
]  # fmt: skip


@pytest.mark.parametrize("patient", TRUNK)
def test_a_disease_reaches_the_maps_and_its_healthy_twin_differs_only_there(patient):
    draw = {"patients_draw": {"through_lesion": True}} if "gallstones" in patient else {}
    scanner = twin_scanner(patient, matrix=144, **draw)
    masks = []
    for seed in range(4):
        scanner = drawn_scanner(scanner, patient, seed) if draw else scanner
        maps = scanner.render(patient, seed)
        masks.append(bool((maps.lesion > 0).any()))
    assert (all if draw else any)(masks) or patient.split("/")[1] in WHOLE
    well = healthy_twin(maps, scanner.patient_library(), scanner.config)
    assert well.record["pathology"] == "healthy"
    # The organs of both are drawn from the same shapes: most of the slice is the same.
    assert float((well.t1_ms != maps.t1_ms).float().mean()) < 0.2


def test_stones_that_no_slice_shows_are_refused_and_a_slice_through_them_shows_them():
    patient = "abdomen/gallstones"
    with pytest.raises(ValueError, match=r"gallstones' lies (.|\n)*through_lesion"):
        twin_scanner(patient, matrix=144)
    item = twin_item(patient, matrix=144, patients_draw={"through_lesion": True})
    drawn = json.loads(item["metadata"]["drawn"])["patient"]
    assert list(drawn) == ["slice_z_mm"] and -51 < drawn["slice_z_mm"] < -21
    twin_scanner(patient, "volume", matrix=144, volume={"partitions": 16, "slice_mm": 5.0})


def test_the_slice_goes_through_the_lesion_and_moves_with_the_drawn_height():
    patient = "abdomen/haemangioma"
    held = []
    for draw in ({"through_lesion": True}, {"through_lesion": True, "slice_z_mm": [10, 10.001]}):
        scanner = drawn_scanner(twin_scanner(patient, matrix=144, patients_draw=draw), patient, 6)
        maps = scanner.render(patient, 6)
        assert bool((maps.lesion > 0).any()) or "slice_z_mm" in draw
        held.append(maps.record["slice_z_mm"] - maps.record["centre_mm"][2])
    assert held == pytest.approx([0.0, 10.0], abs=1e-2)
    plain = twin_scanner(patient, matrix=144).render(patient, 6)
    assert plain.record["slice_z_mm"] == 0.0


def test_the_healthy_twin_drawn_first_lies_at_the_height_of_the_lesion():
    patient, draw = "abdomen/haemangioma", {"through_lesion": True}
    view = drawn_scanner(twin_scanner(patient, matrix=144, patients_draw=draw), patient, 6)
    library, grid = view.patient_library(), {"matrix": 144, "fov_mm": 360.0, "field_t": 3.0}
    ill = library.PatientSpec("abdomen", "haemangioma", 6)
    first = library.render_patient(healthy_spec(ill), **grid)
    maps = library.render_patient(ill, **grid)
    after = library.render_patient(healthy_spec(ill), **grid)
    assert first.record["slice_z_mm"] == maps.record["slice_z_mm"] == maps.record["centre_mm"][2]
    assert torch.equal(first.t1_ms, after.t1_ms)
    with pytest.raises(ValueError, match="needs the seed of its patient"):
        drawn_view(twin_scanner(patient, matrix=144, patients_draw=draw), patient, "a", 5, 1)


def test_a_disease_without_one_place_is_refused():
    with pytest.raises(ValueError, match="splenomegaly has no single lesion"):
        twin_scanner("abdomen/splenomegaly", matrix=144, patients_draw={"through_lesion": True})


def test_only_a_tumour_that_invades_is_grown():
    grown = [p for p in TRUNK if accepted_generators(p, "scan") == GENERATORS]
    assert set(grown) == {*GROWN, "abdomen/liver_lesion", "prostate/cancer"}


@pytest.mark.parametrize("patient", GROWN)
def test_a_grown_tumour_of_the_trunk_reaches_the_maps(patient):
    scanner = twin_scanner(
        patient, matrix=144, generators={patient: [{"name": "fisher_kpp"}]}, item="volume",
        volume={"partitions": 24, "slice_mm": 5.0},
    )  # fmt: skip
    layers = scanner.lesions.slices(scanner, patient, 3, 3.0, 24, 5.0)
    assert sum(float((m.lesion > 0).sum()) for m in layers) > 0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("patient", ["thorax/pneumonia", "female_pelvis/fibroid"])
def test_a_scan_of_the_new_anatomies_is_served(patient, device):
    item = twin_item(patient, matrix=128, device=device)
    assert item["target"].abs().amax() > 0
    assert torch.isfinite(item["target"]).all()


def test_the_lungs_of_a_thorax_thin_out_as_they_fill():
    def lung(**over):
        scanner = twin_scanner(
            "thorax/healthy", matrix=128, physiology={"breathing": True, "levels": 3}, **over
        )
        return scanner.render("thorax/healthy", 3)

    still, maps = lung(), lung(patient_options={"lungs": {"tidal_ml": 900.0}})
    assert "lungs" not in still.record and "lungs" in maps.record


def test_every_anatomy_of_the_library_has_a_row():
    known = {anatomy for anatomy, *_ in patient_twin.list_patients()}
    assert known <= set(ANATOMIES)
