"""Synthetic lesions in the maps of a simulated patient. All data is SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.lesion_insert", reason="needs a spectramr_io with lesion_insert")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_disease import patient_facts
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def _scanner(patient="brain/healthy", lesion=None, **twin):
    anatomy = patient.split("/")[0]
    lesions = {} if lesion is None else {"inserted_lesions": {patient: lesion}}
    config = ScannerTwinConfigSchema(
        matrix=64, patients=[patient], protocols={"t2w": {"tr_ms": 4000, "te_ms": 90}},
        protocol_of={anatomy: ["t2w"]}, scanners={"a": {"snr0": {anatomy: 1e5}}}, **lesions, **twin,
    )  # fmt: skip
    return TwinScanner(config)


@pytest.mark.parametrize("device", DEVICES)
def test_a_healthy_brain_gets_lesions_in_its_tissue_and_its_scan_shows_them(device):
    plain = _scanner()
    with_two = _scanner(lesion={"kind": "ms_lesion", "radius_mm": [5, 8], "count": [2, 2]})
    for scanner in (plain, with_two):
        scanner.device = torch.device(device)
    healthy, maps = (s.render("brain/healthy", 3) for s in (plain, with_two))
    inside = maps.lesion > 0.5
    assert inside.any() and not healthy.lesion.any()
    assert float((maps.t2_ms / healthy.t2_ms)[inside].median()) > 1.2
    assert torch.equal(maps.t2_ms[maps.lesion == 0], healthy.t2_ms[maps.lesion == 0])
    csf = healthy.labels == healthy.label_names.index("csf")
    assert not (maps.lesion[csf] > 0.5).any()
    seeds = {"patient_class": "brain/healthy", "patient_seed": 3, "item_seed": 5, "coil_seed": 1}
    a, b = (s.build("t2w", preset="a", **seeds) for s in (plain, with_two))
    assert b["lesion_mask"].any() and not a["lesion_mask"].any()
    assert not torch.equal(a["target"] * a["scale"], b["target"] * b["scale"])
    assert with_two.visibility("brain/healthy", maps)["t2w"] > 3


def test_the_patient_seed_alone_decides_who_has_a_lesion_and_which():
    lesion = {"kind": "stroke_subacute", "radius_mm": [3, 9], "share": 0.5}
    scanner = _scanner(lesion=lesion)
    found = [scanner.render("brain/healthy", seed).lesion for seed in range(12)]
    assert 0 < sum(bool(x.any()) for x in found) < 12
    assert all(
        torch.equal(x, scanner.render("brain/healthy", i).lesion) for i, x in enumerate(found)
    )


def test_a_knee_has_a_diffusion_map_only_when_it_is_asked_for():
    assert not _scanner("knee/healthy").render("knee/healthy", 3).adc_known
    maps = _scanner("knee/healthy", knee_adc=True).render("knee/healthy", 3)
    assert maps.adc_known and float(maps.adc.max()) > 1e-3
    damaged = {"kind": "cartilage_degenerated", "radius_mm": [4, 8]}
    assert _scanner("knee/healthy", damaged).render("knee/healthy", 3).lesion.any()


def test_the_record_names_what_was_put_in():
    twin = _scanner(lesion={"kind": "oedema", "radius_mm": [3, 9]}).config
    row = patient_facts(twin)["inserted_lesions"]["ranges"]["brain/healthy"]
    assert row["kind"] == "oedema" and row["radius_mm"] == [3, 9] and row["share"] == 1
    assert "ASSUMED" in patient_facts(_scanner("knee/healthy", knee_adc=True).config)["knee_adc"]
    assert not {"inserted_lesions", "knee_adc"} & set(patient_facts(_scanner().config))
