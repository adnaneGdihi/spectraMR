"""What ``spectramr_io`` refuses of a quantity scan is refused when the config is loaded. SIMULATED."""

import re

import pytest

pytest.importorskip("spectramr_io.lung_xenon", reason="needs a spectramr_io with these scans")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from tests.unit.data.plane.datasets._quantity_items import quantity_row

NEEDLE = {"kind": "needle", "tissues": ["white_matter"], "watts": 5.0, "on_s": [0, 9]}


@pytest.mark.parametrize(
    ("name", "over", "message"),
    [
        ("sodium", {"scan": {"concentrations": {"wood": 3.0}}}, "wood"),
        ("sodium", {"patients": ["brain/tumour"]}, "brain/tumour at 3 T: .*tumour_core"),
        ("t1rho", {"field_t": 1.5}, "at 1.5 T"),
        ("t1rho", {"scan": {"t1rho_ms": {"wood": 3.0}}}, "wood"),
        ("elastography", {"scan": {"frequency_hz": 400.0}}, "40 to 90 Hz, not 400"),
        ("elastography", {"scan": {"stiffness": {"wood": {"storage_pa": 1.0, "loss_pa": 0.0}}}}, "wood"),
        ("thermometry", {"scan": {"source": NEEDLE | {"metal": "wood"}}}, "wood"),
        ("thermometry", {"scan": {"source": NEEDLE | {"tissues": ["lung"]}}}, "lung"),
        ("thermometry", {"scan": {"image_times_s": [5, 5]}}, "times"),
        ("carbon", {"scan": {"rates": {"wood": {"kpl": 0.1}}}}, "wood"),
        ("carbon", {"protocol": {"te_ms": 1.0}}, "te_ms"),
        ("xenon", {"field_t": 3.0}, "3 T"),
        ("fluorine", {"scan": {"tube_mm": [0.0, 0.0]}}, "tube"),
        ("press", {"protocol": {"te_ms": 9.0}}, "te"),
        ("phosphorus", {"field_t": 3.0}, "at 3 T"),
        ("deuterium", {"field_t": 3.0}, "at 3 T"),
        ("press", {"scan": {"ppm": [1.80, 1.81]}}, "fewer than two points"),
    ],
)  # fmt: skip
def test_the_words_of_the_library_name_the_protocol_the_class_and_the_field(name, over, message):
    with pytest.raises(ValueError, match=r"protocols\.p \(item: quantity\)") as caught:
        ScannerTwinConfigSchema(**quantity_row(name, **over))
    assert re.search(message, str(caught.value)), str(caught.value)


def test_every_class_and_field_is_asked():
    row = quantity_row("sodium", patients=["brain/healthy", "brain/tumour"])
    with pytest.raises(ValueError, match="brain/tumour"):
        ScannerTwinConfigSchema(**row)
    row["quantity"]["scan"]["concentrations"] = {"tumour_core": 60.0}
    assert ScannerTwinConfigSchema(**row).quantity is not None


def test_a_lesion_that_needs_fine_cells_is_asked_on_those_of_the_scan():
    pytest.importorskip("spectramr_io.aorta_anatomy", reason="needs a spectramr_io with the thorax")
    row = quantity_row("ventilation", patients=["heart/healthy", "thorax/lung_nodule"], matrix=96,
                       protocol={"dwell_us": 5.0, "te_ms": 3.0})  # fmt: skip
    row["fov_mm"] = {"heart": 320.0, "thorax": 320.0}
    assert ScannerTwinConfigSchema(**row).quantity is not None
    with pytest.raises(ValueError, match=r"lung_nodule at 1.5 T: .*pixel"):
        ScannerTwinConfigSchema(**row | {"matrix": 48})
