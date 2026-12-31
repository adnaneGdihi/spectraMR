"""``data.scanner_twin.published_values`` in the served item. All data is SIMULATED."""

import pytest
import torch

from spectramr.data.plane.datasets._scanner_twin_body import healthy_twin
from spectramr.data.plane.datasets._scanner_twin_patient_checks import require_patients_of
from spectramr.data.plane.datasets._scanner_twin_published import measured_table, same_tissue
from spectramr.data.plane.datasets._scanner_twin_record import optional_facts
from spectramr.data.plane.datasets._scanner_twin_tissue import tissue_prepared
from tests.unit.data.plane.datasets._twin_items import DEVICES, twin_config, twin_item, twin_scanner

SE = {"tr_ms": 4000, "te_ms": 90}
TISSUE = {"published_values": ["tissue"], "field_t": 3.0}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("patient", "item"),
    [
        ("abdomen/healthy", "scan"),
        ("abdomen/liver_lesion", "stack"),
        ("abdomen/healthy", "volume"),
        ("heart/infarct/acute", "cine"),
    ],
)
def test_every_kind_serves_the_measured_tissue(patient, item, device):
    plain = twin_item(twin_scanner(patient, item, device=device, field_t=3.0))
    known = twin_item(twin_scanner(patient, item, device=device, **TISSUE))
    assert not torch.equal(plain["input"], known["input"])
    assert not torch.equal(plain["target"], known["target"])


def test_the_values_are_those_of_the_study_and_the_patient_keeps_its_deviation():
    plain, known = (
        twin_scanner("abdomen/healthy", matrix=64, field_t=3.0, **over).render("abdomen/healthy", 5)
        for over in ({}, {"published_values": ["tissue"]})
    )
    spleen = plain.labels == plain.label_names.index("spleen")
    ratio = known.adc[spleen] / plain.adc[spleen]
    assert torch.allclose(ratio, ratio[0].expand_as(ratio)) and float(ratio[0]) != 1.0
    assert torch.equal(known.pd, plain.pd)


def test_a_patient_drawn_again_has_the_same_values():
    scanner = twin_scanner("abdomen/liver_lesion", matrix=64, **TISSUE)
    maps = scanner.render("abdomen/liver_lesion", 5)
    healthy = healthy_twin(maps, config=scanner.config)
    liver = (healthy.labels == healthy.label_names.index("liver")) & (maps.labels == healthy.labels)
    assert healthy.record["published"] and torch.equal(healthy.adc[liver], maps.adc[liver])
    plain = twin_scanner("abdomen/healthy", matrix=64).render("abdomen/healthy", 5)
    assert same_tissue(plain, plain) is plain


@pytest.mark.parametrize(
    ("patient", "name", "row", "over"),
    [
        ("brain/healthy", "cerebral_blood_flow", {"asl": "label"}, {}),
        ("brain/tumour", "permeability", {"contrast_minutes": 2}, {}),
        ("brain/tumour", "perfusion", {"b_value": 500}, {"ivim": {}}),
        ("heart/healthy", "anisotropy", {"b_value": 500}, {"diffusion_tensor": True}),
    ],
)
def test_each_table_reaches_the_maps_of_the_scan(patient, name, row, over):
    over = over | {"protocols": {"p": SE | row}, "matrix": 64}
    anatomy = patient.split("/")[0]
    seen = []
    for names in (None, [name]):
        scanner = twin_scanner(patient, published_values=names, **over)
        maps = scanner.render(patient, 5)
        assert (measured_table(scanner.config, name) is None) == (names is None)
        seen.append(tissue_prepared(scanner, anatomy, "p", maps))
    assert any(
        not torch.equal(getattr(seen[0], q), getattr(seen[1], q)) for q in ("t1_ms", "pd", "adc")
    )


@pytest.mark.parametrize(
    ("patients", "names", "over", "message"),
    [
        ("brain/healthy", ["tissue"], {}, "tissue has no measured value"),
        ("brain/healthy", ["permeability"], {"protocols": {"p": SE | {"contrast_minutes": 2}}},
         "permeability has no measured value"),
        (["abdomen/healthy", "abdomen/fatty_liver"], ["tissue"], {}, "holds pools"),
    ],
)  # fmt: skip
def test_a_table_without_a_value_of_the_patients_is_refused_at_start(
    patients, names, over, message
):
    with pytest.raises(ValueError, match=message):
        require_patients_of(twin_config(patients, published_values=names, **over))


def test_provenance_names_the_tables_only_when_asked():
    plain, known = twin_scanner("abdomen/healthy"), twin_scanner("abdomen/healthy", **TISSUE)
    assert "published_values" not in optional_facts(plain.config, plain)
    assert optional_facts(known.config, known)["published_values"]["tables"] == ["tissue"]


ORGANS = {"patient_options": {"organ_perfusion": True}}
REST = {"patient_options": {"rest_unperfused": True}}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("patient", "row", "over", "tissue"),
    [
        ("abdomen/healthy", {"contrast_minutes": 2}, {}, "liver"),
        ("abdomen/healthy", {"asl": "label"}, {}, "renal_cortex"),
        ("prostate/healthy", {"b_value": 500}, {"ivim": {}}, "prostate_peripheral"),
        ("female_pelvis/healthy", {"contrast_minutes": 2}, {}, "myometrium"),
    ],
)
def test_the_organs_of_the_trunk_take_up_blood_and_agent_when_asked(
    patient, row, over, tissue, device
):
    pytest.importorskip("spectramr_io.body_perfusion", reason="needs a spectramr_io with it")
    over = over | {"protocols": {"p": SE | row}, "matrix": 96, "device": device}
    seen, scans = [], []
    for options in (REST, ORGANS):
        scanner = twin_scanner(patient, **over, **options)
        maps = scanner.render(patient, 5)
        inside = maps.labels == maps.label_names.index(tissue)
        after = tissue_prepared(scanner, patient.split("/")[0], "p", maps)
        seen.append(
            [getattr(m, n)[inside].mean() for m in (maps, after) for n in ("t1_ms", "pd", "adc")]
        )
        scans.append(twin_item(scanner)["target"])
    off, on = seen
    assert off[:3] == off[3:] == on[:3] and on[3:] != on[:3]
    assert not torch.equal(*scans)


def test_a_measured_value_goes_before_an_assumed_one_and_a_brain_keeps_its_table():
    body = pytest.importorskip("spectramr_io.body_perfusion", reason="needs a spectramr_io with it")
    from spectramr_io.published_values import PERFUSION
    from spectramr_io.tissue_flow import CBF

    row = {"protocols": {"p": SE | {"b_value": 500}}, "ivim": {}} | ORGANS
    both = twin_config("abdomen/healthy", published_values=["perfusion"], **row)
    table = measured_table(both, "perfusion")
    assert {k: table[k] for k in PERFUSION} == dict(PERFUSION) and table["ovary"] == body.PERFUSION["ovary"]
    flow = measured_table(twin_config("abdomen/healthy", **row), "cerebral_blood_flow")
    assert {k: flow[k] for k in CBF} == dict(CBF)
    assert measured_table(both, "anisotropy") is None


def test_labelled_blood_that_travels_reaches_the_organs_after_a_stated_time():
    pytest.importorskip("spectramr_io.body_perfusion", reason="needs a spectramr_io with it")
    organs = ("bowel", "liver", "marrow", "muscle", "pancreas", "renal_cortex", "renal_medulla", "spleen")
    late = {"labelled_blood": {"transit_s": dict.fromkeys(organs, 0.8)}}
    row = {"protocols": {"p": SE | {"asl": "label"}}, "matrix": 32}
    items = [
        twin_item("abdomen/healthy", **row, spin_physics=late, **options)["target"]
        for options in (REST, ORGANS)
    ]
    assert not torch.equal(*items)
    with pytest.raises(ValueError, match="transit_s has no value for"):
        twin_config("abdomen/healthy", **row, spin_physics={"labelled_blood": {}}, **ORGANS)
    assert twin_config("abdomen/healthy", **row, spin_physics={"labelled_blood": {}}, **REST)


@pytest.mark.parametrize("device", DEVICES)
def test_the_t1_of_one_study_reaches_the_brain(device):
    given = {"field_t": 3.0, "matrix": 64, "device": device}
    plain, known = (
        twin_scanner("brain/tumour", **given, **over).render("brain/tumour", 5)
        for over in ({}, {"published_values": ["brain_t1"]})
    )
    grey, white = (plain.labels == plain.label_names.index(n) for n in ("cortical_grey", "white_matter"))
    ratios = [float((known.t1_ms[at] / plain.t1_ms[at]).mean()) for at in (grey, white)]
    assert max(abs(r - 1.0) for r in ratios) > 0.02
    assert torch.equal(known.t2_ms[white], plain.t2_ms[white])


def test_fluid_turned_back_to_z_is_brighter():
    row = {"family": "fast_spin_echo", "tr_ms": 3000, "te_ms": 80, "echo_train": 8, "echo_spacing_ms": 10}
    fluid, white = [], []
    for given in ({}, {"sequence": {"restore": True}}):
        scanner = twin_scanner("brain/healthy", matrix=64, protocols={"p": row | given})
        maps = scanner.render("brain/healthy", 5)
        image = twin_item(scanner)["target"][0]
        pooled = {n: torch.nn.functional.avg_pool2d((maps.labels == maps.label_names.index(n)).float()[None], 2)[0] == 1
                  for n in ("ventricle", "white_matter")}  # fmt: skip
        fluid.append(image[pooled["ventricle"]].mean())
        white.append(image[pooled["white_matter"]].mean())
    assert fluid[1] / white[1] > 1.2 * fluid[0] / white[0]


@pytest.mark.parametrize("row", [{"contrast_minutes": 2}, {"asl": "label"}, {"b_value": 500}])
def test_a_tissue_without_a_blood_value_is_refused_at_start_unless_it_is_said_to_have_none(row):
    given = {"protocols": {"p": SE | row}} | ({"ivim": {}} if "b_value" in row else {})
    with pytest.raises(ValueError, match=r"heart/healthy.*myocardium.*rest_unperfused"):
        require_patients_of(twin_config("heart/healthy", **given))
    require_patients_of(twin_config("heart/healthy", **given, **REST))
    require_patients_of(twin_config("brain/healthy", **given))


def test_a_tissue_said_to_have_none_takes_up_no_agent_and_the_others_keep_their_values():
    given = {"protocols": {"p": SE | {"contrast_minutes": 2}}}
    scanner = twin_scanner("brain/tumour", matrix=64, **given)
    rest = twin_scanner("brain/tumour", matrix=64, **given, **REST)
    maps = scanner.render("brain/tumour", 5)
    plain, known = (tissue_prepared(s, "brain", "p", maps) for s in (scanner, rest))
    assert torch.equal(plain.t1_ms, known.t1_ms)
    heart = twin_scanner("heart/healthy", **given, **REST)
    maps = heart.render("heart/healthy", 5)
    wall = maps.labels == maps.label_names.index("myocardium")
    after = tissue_prepared(heart, "heart", "p", maps).t1_ms
    assert torch.equal(after[wall], maps.t1_ms[wall]) and not torch.equal(after, maps.t1_ms)  # its blood does
