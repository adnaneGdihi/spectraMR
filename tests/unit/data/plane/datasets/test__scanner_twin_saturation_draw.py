"""What an item of ``item: saturation`` draws, and what it tells of it. SIMULATED."""

import json

import pytest
import torch

pytest.importorskip("spectramr_io.saturation_scan", reason="needs a spectramr_io with saturation")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import scanner_twin  # noqa: F401  (registers the kinds)
from spectramr.data.plane.datasets._scanner_twin_draws import drawn_view
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

GRE = {"family": "gradient_echo", "tr_ms": 40, "te_ms": 8, "flip_deg": 8, "dummies": 60}
TIMING = {"tr_ms": [35, 50], "te_ms": [7, 9], "flip_deg": [6, 15]}
PRESET = {"snr0": {"brain": 40.0}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
FIELD = {"field_t": {"low": 1.5, "high": 7.0}, "snr0_factor": [0.5, 2.0]}
PULSES = {"b1_ut": [3, 7], "pulse_ms": [8, 12], "pulses": [1, 2], "delay_ms": [0, 1],
          "offset_hz": [1500, 3000]}  # fmt: skip
KNOWN = {"acquisition_vector", "saturation_train"}


def _scanner(draw=None, timing=None, field=None):
    more = lambda v: {"draw": v} if v else {}  # noqa: E731
    row = {"scan": {"kind": "magnetisation_transfer", "offset_hz": 2000.0}, "solutes": [],
           "train": {"b1_ut": 5.0, "pulse_ms": 10.0}, "target": "mt_ratio"}  # fmt: skip
    config = ScannerTwinConfigSchema(
        item="saturation", matrix=32, fov_mm={"brain": 224.0}, patients=["brain/tumour"],
        protocols={"p": GRE | more(timing)}, protocol_of={"brain": ["p"]},
        scanners={"a": PRESET | more(field)}, saturation=row | more(draw), corrects=["noise"],
    )  # fmt: skip
    return TwinScanner.for_item(config, serves_kspace=False)


def _item(scanner, item_seed=5):
    return scanner.build(
        "p", preset="a", patient_class="brain/tumour", patient_seed=3, item_seed=item_seed,
        coil_seed=1,
    )  # fmt: skip


def test_the_batch_tells_what_was_drawn():
    scanner = _scanner(PULSES, TIMING, FIELD)
    first, again, other = (_item(scanner, s) for s in (5, 5, 6))
    for key in first.keys() - {"metadata", "contrast"}:
        assert torch.equal(first[key], again[key]), key
    assert first.keys() >= KNOWN
    for item in (first, other):
        drawn = json.loads(item["metadata"]["drawn"])
        own, play = drawn["saturation"], drawn["protocols"]["p"]
        field = drawn["scanner"]["field_t"]
        for name, (low, high) in PULSES.items():
            assert low <= own[name] <= high, name
        assert item["saturation_b1_ut"].tolist() == pytest.approx([0.0, own["b1_ut"]])
        ppm = own["offset_hz"] / (42.577 * field)
        assert item["offsets_ppm"].tolist() == pytest.approx([ppm, ppm], rel=1e-5)
        train = [own["pulse_ms"], own["pulses"], own["delay_ms"]]
        assert item["saturation_train"].tolist() == pytest.approx(train)
        rows = item["acquisition_vector"]
        assert rows.shape == (2, 12) and torch.equal(rows[0], rows[1])
        told = torch.stack([rows[0, 0] * 1e3, rows[0, 1] * 1e3, rows[0, 3].rad2deg(), rows[0, 8]])
        assert told.tolist() == pytest.approx(
            [play["tr_ms"], play["te_ms"], play["flip_deg"], field], rel=1e-5
        )
        assert rows[0, 10] > 0 and rows[0, 11] == pytest.approx(0.01)
    assert first["metadata"]["drawn"] != other["metadata"]["drawn"]
    assert not torch.equal(first["target"], other["target"])


def test_a_range_moves_the_item_as_its_value_declared_does():
    """The item of a drawn view is that of a config which declares the drawn values."""
    item = _item(_scanner({"b1_ut": [3, 7]}))
    drawn = json.loads(item["metadata"]["drawn"])["saturation"]
    plain = _scanner()
    row = plain.config.saturation
    train = row.train.model_copy(update=drawn)
    plain.config = plain.config.model_copy(
        update={"saturation": row.model_copy(update={"train": train})}
    )
    again = _item(plain)
    assert item.keys() - again.keys() == KNOWN
    for key in again.keys() - {"metadata", "contrast"}:
        assert torch.equal(item[key], again[key]), key


def test_adding_a_range_moves_no_other_draw():
    records = [
        drawn_view(_scanner(draw, TIMING, FIELD), "brain/tumour", "a", 5, 1)[1]
        for draw in (None, {"b1_ut": [3, 7]}, PULSES)
    ]
    assert "saturation" not in records[0]
    assert records[1]["saturation"]["b1_ut"] == records[2]["saturation"]["b1_ut"]
    for record in records[1:]:
        assert {k: record[k] for k in records[0]} == records[0]


def test_every_number_of_pulses_of_the_range_is_drawn():
    scanner = _scanner({"pulses": [1, 2]})
    seen = {
        drawn_view(scanner, "brain/tumour", "a", s, 1)[1]["saturation"]["pulses"] for s in range(30)
    }
    assert seen == {1, 2}


def test_without_a_range_an_item_has_no_new_key():
    assert not KNOWN & _item(_scanner()).keys()
