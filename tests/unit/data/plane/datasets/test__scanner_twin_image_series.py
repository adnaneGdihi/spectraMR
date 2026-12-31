"""The items of several images share one scanner, whose random streams are named after the kind."""

from types import SimpleNamespace

import pytest

from spectramr.data.plane.datasets import _scanner_twin_image_series as series
from spectramr.data.plane.datasets._scanner_twin_quantity import QuantityScanner
from spectramr.data.plane.datasets._scanner_twin_saturation import SaturationScanner
from spectramr.data.plane.datasets._scanner_twin_tracer import TracerScanner

KINDS = {"quantity": QuantityScanner, "saturation": SaturationScanner, "tracer": TracerScanner}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("sampling", ["per_image", "shared"])
def test_the_stream_of_the_lines_keeps_its_name(monkeypatch, kind, sampling):
    images = SimpleNamespace(images=7)
    block = SimpleNamespace(line_sampling=sampling, scan=images, agent=images)
    scanner = object.__new__(KINDS[kind])
    scanner.config = SimpleNamespace(item=kind, **{kind: block})
    monkeypatch.setattr(series, "frame_plays", lambda *args, **given: given)
    want = f"{kind}.lines" if sampling == "per_image" else None
    assert scanner.plays("brain", "p", "a", 1) == {"frames": 7, "own": want}
