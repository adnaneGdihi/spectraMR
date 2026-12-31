"""``data.scanner_twin.saturation``: what a saturation scan takes and refuses, and its target."""

import copy
from typing import Any

import pytest

pytest.importorskip("spectramr_io.saturation_scan", reason="needs a spectramr_io with saturation")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import LATE
from spectramr.config.schemas.data.scanner_twin_task import degradations

ROW: dict[str, Any] = {
    "item": "saturation",
    "matrix": 32,
    "patients": ["brain/healthy"],
    "protocols": {"mt": {"family": "gradient_echo", "tr_ms": 40, "te_ms": 8, "flip_deg": 8,
                         "dummies": 20}},
    "protocol_of": {"brain": ["mt"]},
    "scanners": {
        "a": {"snr0": {"brain": 10.0}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
    },
    "corrects": ["noise"],
    "saturation": {
        "scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0},
        "train": {"b1_ut": 5.0, "pulse_ms": 10.0},
        "solutes": [],
        "target": "mt_ratio",
    },
}  # fmt: skip
CEST = {"kind": "cest", "offsets_ppm": [300.0, -3.5, 3.5]}
EPI = {"family": "echo_planar", "tr_ms": 3000, "te_ms": 40, "flip_deg": 90, "dwell_us": 4.0}


def _config(*changes):
    row = copy.deepcopy(ROW)
    for at, value in changes:
        here = row
        for key in at[:-1]:
            here = here.setdefault(key, {})
        here[at[-1]] = value
    return ScannerTwinConfigSchema(**row)


Q, P, S = ("saturation",), ("protocols", "mt"), ("scanners", "a")
ASYMMETRY = (((*Q, "scan"), CEST), ((*Q, "target"), "asymmetry"))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ([((*Q, "offset"), 3)], "Extra inputs"),
        ([((*Q, "target"), "t1")], "mt_ratio"),
        ([((*Q, "scan"), {"kind": "waves"})], "waves"),
        ([((*Q, "train", "shape"), "sinc")], "gaussian"),
        ([((*Q, "lineshape"), "round")], "super_lorentzian"),
        ([((*Q, "scan"), CEST)], "mt_ratio is formed of scan.kind: magnetisation_transfer"),
        ([((*Q, "target"), "asymmetry")], "asymmetry is formed of scan.kind: cest"),
        ([((*Q, "reference_ppm"), 300.0)], "read by target: asymmetry alone"),
        ([*ASYMMETRY], "needs asymmetry_ppm and reference_ppm"),
        ([*ASYMMETRY, ((*Q, "asymmetry_ppm"), 3.0), ((*Q, "reference_ppm"), 300.0)],
         r"must hold \[-3.0, 3.0\]"),
        ([*ASYMMETRY, ((*Q, "asymmetry_ppm"), 3.5), ((*Q, "reference_ppm"), -3.5)],
         "must differ from both sides"),
        ([*ASYMMETRY, ((*Q, "asymmetry_ppm"), 3.5), ((*Q, "reference_ppm"), 0.0),
          ((*Q, "scan", "offsets_ppm"), [0.0, -3.5, 3.5])], "20 ppm or more from the water line"),
        ([*ASYMMETRY, ((*Q, "asymmetry_ppm"), 3.5), ((*Q, "reference_ppm"), 300.0),
          ((*Q, "scan", "offsets_ppm"), [-3.5, 3.5, 300.0]), (("protocols", "mt"), EPI)],
         "must not start with -3.5 or 3.5"),
        ([((*Q, "values"), {"white_matter": {"bound_ratio": 0.1, "amide_ratio": 0.5}})],
         "'amide_ratio'. belong to no pool"),
        ([((*Q, "line_sampling"), "per_image")], "scanners .'a'. draw none"),
        ([(("corrects",), None)], "must name what the target lacks"),
        ([((*S, "acceleration"), 2.0)], "undersampling"),
        ([((*S, "b0_hz_max"), 20.0)], "b0"),
        ([((*S, "coils"), {"kind": "loop_ring"}), (("field_t",), 1.5)], "receive_bias"),
        ([((*S, "errors"), {"motion": {"kind": "step", "translation_mm": 1.0,
                                       "rotation_deg": 1.0}})], "motion"),
        ([((*S, "errors"), {"slice_profile": "small_tip"})], "slice_profile"),
        ([((*P, "flip_deg"), None)], "flip_deg"),
        ([(("protocols", "mt"), {"family": "spin_echo", "tr_ms": 500, "te_ms": 15})], "spin_echo"),
        ([(("blood_flow",), {})], "blood_flow is read by item"),
        ([(("scan_sum",), "separable")], "scan_sum"),
        # What the library is asked.
        ([((*Q, "solutes"), ["sugar"])], "unknown solutes"),
        ([((*Q, "values"), {"white": {"bound_ratio": 0.1}})], "unknown label 'white'"),
        ([((*Q, "values"), {"white_matter": {"bound": 0.1}})], "unknown quantities"),
        ([((*Q, "train", "gap_ms"), 2.0)], "gap_ms needs more than one pulse"),
        ([((*Q, "train", "pulses"), 9)], "do not fit"),
        ([((*Q, "scan", "offset_hz"), 0.0)], "off the water line"),
        ([(("field_t",), 0.55)], "not at 0.55 T"),
        ([((*S, "field_t"), 9.4)], "not at 9.4 T"),
        ([((*Q, "table"), "fitted")], "fitted"),
        ([((*Q, "measured"), [])], "at least 1 item"),
        ([((*Q, "measured"), ["amide_ratio"])], "'amide_ratio'. belong to no pool"),
        ([((*Q, "measured"), ["bound_size"])], "measured holds quantities of"),
        ([((*Q, "solutes"), ["amide"]), ((*Q, "measured"), ["amide_ratio"])],
         "not measured but assumed"),
        ([(("protocols", "mt"), {"family": "echo_planar", "tr_ms": 2000, "te_ms": 40,
                                 "flip_deg": 90, "dummies": 3})], "takes no dummies"),
    ],
)  # fmt: skip
def test_what_a_scan_does_not_read_or_the_library_not_simulate_is_refused(changes, message):
    with pytest.raises(ValueError, match=message):
        _config(*changes)


@pytest.mark.parametrize(
    "patient",
    [
        "healthy",
        "multiple_sclerosis",
        "stroke/acute",
        "stroke/subacute",
        "stroke/chronic",
        "tumour",
    ],
)
def test_every_brain_patient_is_taken(patient):
    _config((("patients",), [f"brain/{patient}"]), (("matrix",), 128))


def test_a_knee_is_taken():
    _config(
        (("patients",), ["knee/healthy"]), (("protocol_of",), {"knee": ["mt"]}),
        ((*S, "snr0"), {"knee": 9.0}),
    )  # fmt: skip


def test_a_measured_quantity_may_be_given():
    """Of what the tissues of a healthy head assume, ``values`` holds all."""
    from spectramr_io.patient_twin import PatientSpec, render_patient
    from spectramr_io.tissue_pools import tissue_pools

    maps = render_patient(PatientSpec("brain", "healthy", 0), matrix=32, fov_mm=224.0, field_t=3.0)
    assumed = tissue_pools(maps, solutes=["amide"]).record["assumptions"]
    values = {label: {"amide_ratio": 1e-3} for label, q in assumed.items() if "amide_ratio" in q}
    assert values
    asked = (((*Q, "solutes"), ["amide"]), ((*Q, "measured"), ["amide_ratio"]))
    assert _config(*asked, ((*Q, "values"), values)).saturation.measured == ("amide_ratio",)


def test_a_field_without_values_is_taken_when_asked():
    _config((("field_t",), 0.55), ((*Q, "extrapolate"), True))


def test_a_repeated_offset_is_read_where_the_series_has_settled():
    config = _config(
        *ASYMMETRY, ((*Q, "asymmetry_ppm"), 3.5), ((*Q, "reference_ppm"), 300.0),
        ((*Q, "scan", "offsets_ppm"), [-3.5, 300.0, 300.0, -3.5, 3.5]),
        (("protocols", "mt"), EPI),
    )  # fmt: skip
    assert [config.saturation.scan.image_at(ppm) for ppm in (300.0, -3.5, 3.5)] == [2, 3, 4]


def test_the_values_of_a_simulated_pool_are_taken():
    values = {"white_matter": {"bound_ratio": 0.1, "amide_ratio": 0.001}}
    _config(((*Q, "values"), values), ((*Q, "solutes"), ["amide"]))


@pytest.mark.parametrize("line", ["super_lorentzian", "gaussian", "lorentzian"])
def test_every_line_is_the_librarys(line):
    _config(((*Q, "lineshape"), line))


def test_a_map_lacks_every_error_and_a_series_those_that_are_named():
    errors = {"b0_hz_max": 20.0, "b1_range": [0.9, 1.1], "acceleration": 2.0,
              "digitiser": {"bits": 12}, "errors": {"eddy": [[0.02, 10.0]]}}  # fmt: skip
    changes = [((*S, k), v) for k, v in errors.items()]
    every = ["noise", "undersampling", "digitiser", "b0", "b1", "eddy"]
    config = _config(*changes, (("corrects",), every))
    found = degradations(config, config.scanners["a"])
    assert set(found["input_only"]) == set(every) and not found["input_and_target"]
    series = [*changes, ((*Q, "target"), "series")]
    config = _config(*series, (("corrects",), every[:4]))
    found = degradations(config, config.scanners["a"])
    assert set(found["input_and_target"]) == {"b1", "eddy"}
    with pytest.raises(ValueError, match="digitiser"):
        _config(*series, (("corrects",), every[:2]))
    with pytest.raises(ValueError, match="no scanner puts in the input alone"):
        _config((("corrects",), ["noise", "b0"]))


def test_the_option_stays_out_of_every_other_plan():
    field = ScannerTwinConfigSchema.model_fields["saturation"]
    assert field.json_schema_extra == LATE and field.default is None
