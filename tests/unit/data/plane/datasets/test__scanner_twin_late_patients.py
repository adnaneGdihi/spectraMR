"""The hip and the later diseases of the head, the spine, the neck and the joints in an item. SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.late_lesions", reason="needs a spectramr_io with these diseases")

from spectramr_io import patient_twin
from spectramr_io.late_lesions import DISEASES

from spectramr.config.schemas.data.scanner_twin_generators import GENERATORS, accepted_generators
from spectramr.config.schemas.data.scanner_twin_patient_options import ENHANCED
from spectramr.data.plane.datasets._scanner_twin_body import healthy_twin
from spectramr.data.plane.datasets._scanner_twin_disease import healthy_spec, small_record
from tests.unit.data.plane.datasets._twin_items import (
    DEVICES,
    drawn_scanner,
    twin_config,
    twin_item,
    twin_scanner,
)

LATE = sorted(
    {f"{a}/{name}" for a, name, _ in patient_twin.list_patients() if name in DISEASES}
)  # fmt: skip
#: The pixels that a joint of cartilage needs, mm; the others take 1.5.
FINE = {"hip/labral_tear": 0.8, "hip/osteoarthritis": 0.95, "knee/osteoarthritis": 0.95}
STAGE = {"subdural_haematoma": "/acute", "modic_change": "/type_1"}
FOV = {"hip": 240.0, "brain": 224.0, "knee": 84.0, "lumbar_spine": 240.0, "neck": 160.0, "shoulder": 160.0}  # fmt: skip


def _grid(patient):
    fov = FOV[anatomy := patient.split("/")[0]]
    n = 2 * int(fov / FINE.get(patient, 1.4) / 2 + 1)
    return {"matrix": n, "fov_mm": {anatomy: fov}}


@pytest.mark.parametrize("patient", LATE)
def test_a_disease_reaches_the_maps_and_its_healthy_twin_differs_only_there(patient):
    draw = {"patients_draw": {"slice_z_mm": [-21, -20.9]}} if "epilepsy" in patient else {}
    name = patient + STAGE.get(patient.split("/")[1], "")
    scanner = twin_scanner(name, **_grid(patient), **draw)
    scanner = scanner if not draw else drawn_scanner(scanner, name)
    maps = scanner.render(name, 3)
    shape = not DISEASES[patient.split("/")[1]]  # a change of the whole organ, without a mask
    assert bool((maps.lesion > 0).any()) is not shape
    well = healthy_twin(maps, scanner.patient_library(), scanner.config)
    assert well.record["pathology"] == "healthy" and not bool((well.lesion > 0).any())
    differs = float((well.t1_ms != maps.t1_ms).float().mean())
    assert 0 < differs < (0.5 if patient.startswith(("brain", "lumbar")) else 0.2)


def test_one_name_in_two_joints_is_two_diseases():
    hip, knee = (twin_scanner(p, **_grid(p)).render(p, 3) for p in ("hip/osteoarthritis", "knee/osteoarthritis"))  # fmt: skip
    assert (hip.record["anatomy"], knee.record["anatomy"]) == ("hip", "knee")


def test_a_small_hippocampus_lies_below_the_reference_slice():
    with pytest.raises(ValueError, match="through_lesion"):
        twin_config("brain/epilepsy_sclerosis", matrix=128)
    twin_config("brain/epilepsy_sclerosis", "volume", volume={"partitions": 16, "slice_mm": 5.0})


def test_only_a_metastasis_is_grown():
    assert {p for p in LATE if accepted_generators(p, "scan") == GENERATORS} == {
        "brain/metastases", "lumbar_spine/vertebral_metastasis",
    }  # fmt: skip


@pytest.mark.parametrize("patient", ["brain/metastases", "lumbar_spine/vertebral_metastasis"])
def test_a_grown_metastasis_reaches_the_maps(patient):
    scanner = twin_scanner(
        patient, generators={patient: [{"name": "fisher_kpp"}]}, **_grid(patient)
    )
    assert bool((scanner.render(patient, 3).lesion > 0).any())


@pytest.mark.parametrize("anatomy", ["brain", "lumbar_spine", "neck"])
def test_a_true_shape_is_another_drawing_of_the_same_patient(anatomy):
    name = f"{anatomy}/healthy"
    plain, true = (
        twin_scanner(name, **_grid(name), **options).render(name, 3)
        for options in ({}, {"patient_options": {"details": ["true_shape"]}})
    )
    assert true.record["details"] == ("true_shape",) or "true_shape" in true.record["details"]
    assert 0.02 < float((plain.labels != true.labels).float().mean()) < 0.7


def test_only_the_diseases_of_a_disc_act_on_each_other_in_a_spine():
    disc, other = "lumbar_spine/disc_degeneration+disc_herniation", "lumbar_spine/modic_change/type_1+disc_herniation"  # fmt: skip
    over = _grid("lumbar_spine/x") | {"patient_options": {"interaction": "combined"}}
    scanner = twin_scanner([disc, other], **over)
    assert "degenerated disc" in str(scanner.render(disc, 3).record["overlap_rule"])
    assert "degenerated disc" not in str(scanner.render(other, 3).record["overlap_rule"])


def test_agent_shortens_the_t1_of_what_takes_it_up_and_of_nothing_else():
    asked = {"patient_options": {"contrast_agent": True}}
    for name in ("brain/meningioma", "brain/white_matter_disease+metastases"):
        plain, after = (twin_scanner(name, **_grid(name), **o).render(name, 3) for o in ({}, asked))
        moved = plain.t1_ms != after.t1_ms
        assert bool(moved.any()) and bool((after.t1_ms <= plain.t1_ms).all())
        assert bool((after.lesion > 0)[moved].all())
        spec = twin_scanner(name, **_grid(name), **asked)
        well = healthy_twin(after, spec.patient_library(), spec.config)
        assert well.record["pathology"] == "healthy"


def test_the_diseases_that_take_up_agent_are_those_of_the_library():
    for anatomy, name, stage in patient_twin.list_patients():
        if anatomy != "brain" or name == "healthy":
            continue
        spec = patient_twin.PatientSpec(anatomy, name, 1, stage=stage, contrast_agent=True)
        if name in ENHANCED:
            small_record(spec)
            assert not healthy_spec(spec).contrast_agent
            continue
        with pytest.raises(ValueError, match="contrast_agent"):
            small_record(spec)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("patient", ["hip/avascular_necrosis", "brain/subdural_haematoma/acute"])
def test_a_scan_is_served(patient, device):
    item = twin_item(patient, device=device, **_grid(patient))
    assert item["target"].abs().amax() > 0
    assert torch.isfinite(item["target"]).all()
