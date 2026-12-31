"""The spectra of ``scan.kind: spectra`` and the amounts behind them. All data is SIMULATED."""

import json

import pytest

pytest.importorskip("spectramr_io.deuterium", reason="needs a spectramr_io with these scans")

from tests.unit.data.plane.datasets._quantity_items import SCANS, quantity_of, quantity_scanner

READOUTS = ("press", "mega_press", "phosphorus", "deuterium")


def _peak(item, ppm, half=0.15):
    """The size of the first scan's spectrum about ``ppm``, per pixel."""
    points = item["spectrum_ppm"].numel()
    real, imag = item["input"][:points], item["input"][points : 2 * points]
    near = (item["spectrum_ppm"] - ppm).abs() < half
    return (real**2 + imag**2).sqrt()[near].amax(0) * item["scale"]


def test_a_metabolite_peaks_at_its_shift_in_the_tissue_that_holds_it():
    more = {"concentrations": {"white_matter": {"NAA": 30.0}}}
    a, b = quantity_of(quantity_scanner("press")), quantity_of(quantity_scanner("press", scan=more))
    changed = b["target"][0] > a["target"][0] + 5
    assert changed.any()
    assert float((_peak(b, 2.01)[changed] / _peak(a, 2.01)[changed]).mean()) > 1.25
    assert (a["target"][1:] == b["target"][1:]).all()


def test_the_macromolecules_and_the_water_reach_the_spectrum():
    base = quantity_of(quantity_scanner("press", scan={"ppm": None}))
    wet = {"kind": "press", "water_residual": 0.01}
    item = quantity_of(quantity_scanner("press", scan={"ppm": None, "readout": wet}))
    assert _peak(item, 4.7).amax() > 2 * _peak(base, 4.7).amax()
    broad = {"kind": "press", "macromolecules": True}
    item = quantity_of(quantity_scanner("press", scan={"readout": broad}))
    plain = quantity_of(quantity_scanner("press"))
    assert ((item["input"] * item["scale"]) - (plain["input"] * plain["scale"])).norm() > 0


def test_the_editing_shows_gaba_and_the_fit_finds_it():
    item = quantity_of(quantity_scanner("mega_press"))
    assert float(item["input_estimate"][1] / item["target"][1]) == pytest.approx(1.0, abs=0.2)
    on, off = item["input"].unflatten(0, (2, 2, -1))
    assert (on - off).norm() > 0.05 * off.norm()


def test_the_label_of_deuterium_grows_with_the_minutes_after_the_dose():
    early, late = (
        quantity_of(
            quantity_scanner("deuterium", scan={"readout": {"kind": "deuterium", "minutes": m}})
        )
        for m in (10.0, 90.0)
    )
    assert late["target"][1] > early["target"][1]
    assert float(late["input_estimate"][1] / late["target"][1]) == pytest.approx(1.0, abs=0.1)
    drawn = {"readout": {"kind": "deuterium", "minutes": [10.0, 90.0]}}
    facts = json.loads(
        quantity_of(quantity_scanner("deuterium", scan=drawn))["metadata"]["quantity"]
    )
    assert 10.0 < facts["minutes"] < 90.0


@pytest.mark.parametrize("name", READOUTS)
def test_an_unknown_metabolite_is_named_with_those_that_are_known(name):
    with pytest.raises(ValueError, match=r"no metabolites \['Unobtainium'\]; known: "):
        quantity_scanner(name, scan={"metabolites": ["Unobtainium"]})


def test_the_text_of_a_readout_says_that_it_is_no_pulseq_file():
    text, facts = quantity_scanner("press").full_sequence("brain", "p", 5.0)
    assert text.startswith("# No Pulseq file")
    assert facts.te_s == pytest.approx(0.035) and facts.duration_s == pytest.approx(1.5 * 256)
    assert SCANS["press"][1]["tr_ms"] == 1500
