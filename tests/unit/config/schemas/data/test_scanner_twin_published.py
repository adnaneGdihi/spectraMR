"""``data.scanner_twin.published_values``: what must read a table for a run to ask for it."""

import pytest
from pydantic import ValidationError

from tests.unit.data.plane.datasets._twin_items import twin_config

SE = {"tr_ms": 4000, "te_ms": 90}
READ = {
    "cerebral_blood_flow": {"protocols": {"p": SE | {"asl": "label"}}},
    "perfusion": {"protocols": {"p": SE | {"b_value": 500}}, "ivim": {}},
    "permeability": {"protocols": {"p": SE | {"contrast_minutes": 2}}},
    "anisotropy": {"protocols": {"p": SE | {"b_value": 500}}, "diffusion_tensor": True},
}


@pytest.mark.parametrize("name", list(READ))
def test_a_table_needs_what_reads_it(name):
    assert twin_config("heart/healthy", published_values=[name], **READ[name])
    with pytest.raises(ValidationError, match=f"{name} is read by"):
        twin_config("heart/healthy", published_values=[name])


def test_a_fraction_of_the_run_leaves_no_perfusion_to_read():
    over = READ["perfusion"] | {"ivim": {"fraction": 0.1}}
    with pytest.raises(ValidationError, match="ivim without a fraction"):
        twin_config("heart/healthy", published_values=["perfusion"], **over)


@pytest.mark.parametrize(
    ("patient", "over", "message"),
    [
        ("heart/infarct/acute", {"field_t": 1.5}, "the values of 3 T"),
        ("connected_body/healthy", {"connected_body": {}}, "which acts on one anatomy"),
        ("brain/tumour", {"item": "course"}, "published_values"),
    ],
)
def test_tissue_values_are_refused_where_they_do_not_hold(patient, over, message):
    over = dict(over)
    with pytest.raises(ValidationError, match=message):
        twin_config(patient, over.pop("item", "scan"), published_values=["tissue"], **over)


def test_a_run_reads_blood_where_a_protocol_or_the_perfusion_does():
    from types import SimpleNamespace as Row

    from spectramr.config.schemas.data.scanner_twin_published import blood_is_read

    def run(ivim=None, **protocol):
        play = Row(**{"asl": None, "contrast_minutes": None} | protocol)
        return Row(protocols={"p": play}, protocol_of={"brain": ["p"]}, spin_physics=None, ivim=ivim)

    assert not blood_is_read(run()) and not blood_is_read(run(ivim=Row(fraction=0.1)))
    assert all(map(blood_is_read, (run(asl="label"), run(contrast_minutes=1.0), run(Row(fraction=None)))))


@pytest.mark.parametrize(
    ("patient", "over", "message"),
    [
        ("brain/healthy", {"field_t": 1.5}, "the values of 3 T"),
        ("heart/healthy", {}, "patients has none"),
        (
            "brain/healthy",
            {"patient_options": {"tissue_scale": {"white_matter": [1.1, 1, 1, 1]}}},
            "tissue_scale sets too",
        ),
    ],
)
def test_the_t1_of_the_brain_is_refused_where_it_does_not_hold(patient, over, message):
    assert twin_config("brain/healthy", published_values=["brain_t1"], field_t=3.0)
    with pytest.raises(ValidationError, match=message):
        twin_config(patient, published_values=["brain_t1"], **{"field_t": 3.0, **over})
