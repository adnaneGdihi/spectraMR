"""What the scans of ``data.scanner_twin.quantity`` share. All data is SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.lung_xenon", reason="needs a spectramr_io with these scans")

from spectramr.config.schemas.data.scanner_twin_quantity import QUANTITIES
from spectramr.core.quantity_scan import (
    disease_record,
    drawn,
    library,
    scan_of,
    sequence_of,
    site,
    written,
)
from tests.unit.data.plane.datasets._quantity_items import quantity_scanner


def test_every_scan_but_the_spectra_is_registered():
    for kind, row in QUANTITIES.items():
        if not row.spectra:
            assert callable(scan_of(kind).take)


def test_the_written_carbon_sequence_is_the_one_the_library_plays():
    scanner = quantity_scanner("carbon")
    scan, [p] = scanner.config.quantity.scan, scanner.config.protocols.values()
    lib = library("hyperpolarised_carbon", "CarbonProtocol")
    maps = scanner.render("brain/healthy", 3)
    plan = lib.CarbonProtocol(matrix=(32, 32), te_ms=p.te_ms, dwell_us=p.dwell_us,
                              flip_deg=scan.flips_deg)  # fmt: skip
    text = written(p, scan, (32, 32), maps.fov_mm, maps.slice_mm)
    assert sequence_of(text, p).md5 == plan.sequence(0, maps).md5


def test_the_written_xenon_sequence_is_the_one_the_library_plays():
    scanner = quantity_scanner("xenon")
    scan, [p] = scanner.config.quantity.scan, scanner.config.protocols.values()
    lib, maps = library("lung_xenon", "XenonProtocol"), scanner.render("heart/healthy", 3)
    plan = lib.XenonProtocol((32, 32), p.tr_ms, p.flip_deg, scan.dissolved_flip_deg, p.te_ms,
                             p.dwell_us, p.pulse_ms)  # fmt: skip
    text = written(p, scan, (32, 32), maps.fov_mm, maps.slice_mm)
    assert sequence_of(text, p).md5 == plan.sequence(maps, gas=True).md5


def test_values_and_places_are_drawn_from_the_generator():
    maps = quantity_scanner("sodium").render("brain/healthy", 3)
    draws = [torch.Generator().manual_seed(s) for s in (1, 1, 2)]
    values = [drawn({"a": (0.0, 1.0), "b": 2.0}, g) for g in draws]
    assert values[0] == values[1] != values[2] and values[2]["b"] == 2.0
    a, b, c = (site(maps, g, ("white_matter",)) for g in draws)
    assert a == b != c
    with pytest.raises(ValueError, match="lung"):
        site(maps, draws[0], ("lung",))


def test_a_disease_is_found_alone_and_among_several():
    alone = {"pathology": "pneumonia", "side": "left"}
    several = {"pathology": "pneumonia+cirrhosis", "diseases": [alone, {"pathology": "cirrhosis"}]}
    assert disease_record(alone, "pneumonia") is alone is disease_record(several, "pneumonia")
    assert disease_record(several, "gallstones") is None


def test_a_library_without_the_scans_is_named():
    with pytest.raises((ImportError, RuntimeError, ValueError), match="no_such_module"):
        library("no_such_module", "anything")
