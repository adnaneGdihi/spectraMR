"""``scanner_twin.patient_options`` is refused where no patient reads it."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_patient_options import _check_heights

GRE = {"family": "gradient_echo", "tr_ms": 8.0, "te_ms": 3.0, "flip_deg": 12}


def _config(patients=("brain/tumour",), over=None, **options):
    row = {"patients": list(patients), "patient_options": options} | (over or {})
    anatomies = {p.split("/")[0] for p in patients}
    if anatomies - {"brain", "knee"}:
        row |= {
            "protocols": {"p": GRE},
            "protocol_of": {a: ["p"] for a in anatomies},
            "scanners": {"a": {"snr0": dict.fromkeys(anatomies, 6.0)}},
        }
    return ScannerTwinConfigSchema.model_validate(row)


@pytest.mark.parametrize(
    ("patients", "options", "match"),
    [
        (("brain/tumour",), {}, "sets nothing"),
        (("brain/tumour",), {"sex": "female"}, "needs age_years"),
        (("brain/tumour",), {"age_years": [60, 40]}, "must not descend"),
        (("knee/healthy",), {"age_years": [40, 60]}, "read by brain, heart, prostate"),
        (("brain/healthy",), {"ageing_per_decade": 0.1}, "ageing_per_decade needs age_years"),
        (("heart/healthy",), {"age_years": [40, 60], "ageing_per_decade": 0.1}, "read by brains"),
        (("brain/healthy",), {"lungs": {}}, "beside a heart"),
        (("heart/healthy",), {"lungs": {}}, "needs physiology.breathing"),
        (("heart/healthy",), {"details": ["atria"]}, "atria lie 28 to 100 mm"),
        (("fetus/healthy",), {"details": ["fetal_organs"]}, "fetal_organs lie"),
        (("brain/tumour",), {"interaction": "combined"}, "several diseases"),
        (
            ("brain/multiple_sclerosis+dementia",),
            {"interaction": "combined"},
            "whose lesions can meet",
        ),
        (
            ("brain/multiple_sclerosis+hydrocephalus",),
            {"interaction": "combined"},
            "whose lesions can meet",
        ),
        (
            ("lumbar_spine/modic_change/type_1+disc_herniation",),
            {"interaction": "combined"},
            "with disc_degeneration and disc_herniation",
        ),
        (("brain/stroke",), {"contrast_agent": True}, "contrast_agent is taken up by"),
        (("brain/healthy",), {"details": ["sinuses"]}, "sinuses lie .*slice_z_mm.*susceptibility"),
        (("brain/healthy",), {"details": ["gyri", "hippocampus"]}, "hippocampus lie"),
    ],
)
def test_an_option_nobody_reads_is_refused(patients, options, match):
    with pytest.raises(ValueError, match=match):
        _config(patients, **options)


def test_an_item_that_does_not_serve_it_refuses_it():
    with pytest.raises(ValueError, match="patient_options is read by item"):
        ScannerTwinConfigSchema.model_validate(
            {
                "patients": ["heart/healthy"],
                "item": "phase_contrast",
                "phase_contrast": {},
                "protocols": {
                    "p": {"family": "phase_contrast", "tr_ms": 20, "te_ms": 6, "flip_deg": 20}
                },
                "protocol_of": {"heart": ["p"]},
                "scanners": {"a": {"snr0": {"heart": 6}}},
                "patient_options": {"details": ["coronary_arteries"]},
            }
        )


def test_a_config_without_it_dumps_as_before():
    from spectramr.config.schemas.data.scanner_twin_options import stated

    assert "patient_options" not in stated(ScannerTwinConfigSchema())
    row = stated(_config(age_years=[30, 40]))["patient_options"]
    assert row["age_years"] == [30.0, 40.0] and not {"lungs", "tissue_scale"} & set(row)


def test_a_late_anatomy_is_in_a_digest_only_with_its_own_values():
    from spectramr.config.schemas.data.scanner_twin_options import stated

    plain = ScannerTwinConfigSchema()
    assert plain.fov_mm["neck"] == 200.0 and "neck" not in stated(plain)["fov_mm"]
    wide = plain.model_copy(update={"fov_mm": plain.fov_mm | {"neck": 220.0}})
    assert stated(wide)["fov_mm"]["neck"] == 220.0


_SLAB = SimpleNamespace(partitions=16, slice_mm=5.0)


@pytest.mark.parametrize(
    ("scan", "reached"),
    [
        ({"patients_draw": SimpleNamespace(slice_z_mm=(-30.0, 0.0))}, True),
        ({"patients_draw": SimpleNamespace(slice_z_mm=(-5.0, 30.0))}, False),
        ({"patients_draw": SimpleNamespace(slice_z_mm=(-80.0, -50.0))}, False),
        ({"item": "volume", "volume": _SLAB}, True),
        ({"item": "volume", "volume": SimpleNamespace(partitions=4, slice_mm=4.0)}, False),
        ({"item": "stack", "neighbor_slices": 4}, True),
        ({"item": "stack", "neighbor_slices": 1}, False),
        ({"item": "stack", "neighbor_slices": 4, "slice_mm": {"brain": 1.0}}, False),
        ({"susceptibility": True}, False),  # its air is that of the sinuses alone
    ],
)
def test_the_hippocampus_needs_slices_that_reach_it(scan, reached):
    config = SimpleNamespace(
        **{
            "item": "scan",
            "patients_draw": None,
            "volume": None,
            "phase_contrast": None,
            "functional": None,
        }
        | dict.fromkeys(("slice_mm", "measured", "scan", "labelled", "head"))
        | {"susceptibility": False, "neighbor_slices": None, "patients": ["brain/healthy"]}
        | {"patient_options": SimpleNamespace(details=["gyri", "hippocampus"])}
        | scan
    )
    with nullcontext() if reached else pytest.raises(ValueError, match="hippocampus lie"):
        _check_heights(config, "patient_options")


def test_a_heart_takes_its_size_from_one_option():
    both = {"heart_function": {"heart/healthy": {"ejection_fraction": 0.6}}}
    with pytest.raises(ValueError, match="both set the size"):
        _config(("heart/healthy",), both, age_years=[30, 60])


def test_a_breath_is_no_deeper_than_the_drawn_motion():
    breath = {"physiology": {"breathing": True}}
    with pytest.raises(ValueError, match="tidal_ml is at most rest_ml"):
        _config(("heart/healthy",), breath, lungs={"rest_ml": 400.0})
    assert _config(("heart/healthy",), breath, lungs={}).patient_options.lungs.rest_ml == 2800.0


def test_sinuses_are_read_through_the_field_of_their_air():
    config = ScannerTwinConfigSchema.model_validate(
        {
            "patients": ["brain/healthy"],
            "susceptibility": True,
            "patient_options": {"details": ["sinuses"]},
        }
    )
    assert config.patient_options.details == ["sinuses"]


def test_a_disease_that_no_slice_shows_is_refused():
    stones = ("abdomen/gallstones",)
    with pytest.raises(ValueError, match=r"gallstones' lies -51 to -21 mm"):
        _config(stones, details=["true_shape"])
    for draw in ({"through_lesion": True}, {"slice_z_mm": [-40, -30]}):
        assert _config(stones, {"patients_draw": draw}, details=["true_shape"])


def test_the_perfusion_of_the_organs_needs_a_trunk_and_a_scan_that_reads_it():
    for patients, match in ((("brain/tumour",), "none is listed"), (("prostate/cancer",), "the run has none")):
        with pytest.raises(ValueError, match=f"organ_perfusion is .*{match}"):
            _config(patients, organ_perfusion=True)
    after = {"protocols": {"p": GRE | {"contrast_minutes": 1}}, "protocol_of": {"prostate": ["p"]}}
    row = {"patients": ["prostate/cancer"], "scanners": {"a": {"snr0": {"prostate": 6}}}} | after
    config = ScannerTwinConfigSchema(**row, patient_options={"organ_perfusion": True})
    assert config.patient_options.organ_perfusion
