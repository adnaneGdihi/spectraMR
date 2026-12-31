"""``protocols.*.ideal_spoiling`` of a slice: refused by name without the library, and played."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("spectramr_io.sequence_encoding", reason="needs a spectramr_io with sequences")

from spectramr_io.pulseq import PulseqSequence

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets import _scanner_twin_library
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

SERVED = hasattr(PulseqSequence, "ideal_spoiling")
SEEDS = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1, "patient_class": "brain/healthy"}
MOVED = {"motion": {"kind": "step", "translation_mm": 3.0, "rotation_deg": 3.0}}


def _build(tr_ms=200.0, errors=None, **row):
    # A refocusing pulse off 180 degrees stores signal that the closed form leaves out.
    quiet = {"snr0": {"brain": 1e6}, "acceleration": 1.0, "b0_hz_max": 0.0, "b1_range": [1, 1]}
    scanner = quiet | {"errors": errors}
    config = ScannerTwinConfigSchema(
        matrix=32, patients=["brain/healthy"], scanners={"a": scanner},
        protocols={"p": {"tr_ms": tr_ms, "te_ms": 20, **row}}, protocol_of={"brain": ["p"]},
    )  # fmt: skip
    return TwinScanner(config).build("p", preset="a", **SEEDS)


def test_a_library_without_it_is_refused_and_not_asked_when_off(monkeypatch):
    old = SimpleNamespace(PulseqSequence=object)
    monkeypatch.setattr(_scanner_twin_library, "part", lambda *_: old)
    encoding = SimpleNamespace(encode=lambda text: text)
    monkeypatch.setattr(_scanner_twin_library, "sequences", lambda: (None, encoding))
    assert _scanner_twin_library.encoded_text("seq", False) == "seq"
    with pytest.raises(ValueError, match=r"protocols\.\*\.ideal_spoiling of a slice needs"):
        _scanner_twin_library.encoded_text("seq", True)


@pytest.mark.skipif(not SERVED, reason="needs a spectramr_io whose read_pulseq drops the signal")
def test_an_erred_spin_echo_of_short_tr_is_played_only_with_it():
    with pytest.raises(ValueError, match="more than 4096"):
        _build(errors=MOVED)
    item = _build(errors=MOVED, ideal_spoiling=True)
    assert (item["input"] - item["target"]).abs().max() > 1e-2  # the patient moved


@pytest.mark.skipif(not SERVED, reason="needs a spectramr_io whose read_pulseq drops the signal")
def test_the_target_of_an_erred_scan_is_then_the_closed_form():
    played = _build(errors=MOVED, ideal_spoiling=True)["target"]
    closed = _build()["target"]
    scale = (played * closed).sum() / (closed * closed).sum()  # an item is scaled by its input
    torch.testing.assert_close(played, scale * closed, atol=2e-3, rtol=0)
