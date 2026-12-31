"""The stack item against the session of the same seeds; needs a library with patient_volume."""

from typing import Any

import pytest
import torch

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema


def test_the_central_slice_is_the_session_and_the_neighbours_differ():
    pytest.importorskip("spectramr_io.patient_volume")
    import spectramr.data.plane.datasets.scanner_twin  # noqa: F401  (registers the kinds)
    from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner

    base: dict[str, Any] = {
        "matrix": 64,
        "patients": ["brain/tumour"],
        "protocols": {"t1w": {"tr_ms": 500, "te_ms": 15}, "pdw": {"tr_ms": 4000, "te_ms": 15}},
        "protocol_of": {"brain": ["t1w", "pdw"]},
    }
    seeds: dict[str, Any] = {
        "protocol": "stack", "patient_class": "brain/tumour", "preset": "nominal",
        "patient_seed": 7, "item_seed": 8, "coil_seed": 9,
    }  # fmt: skip
    stack = TwinScanner(ScannerTwinConfigSchema(**base, item="stack", neighbor_slices=1))
    session = TwinScanner(ScannerTwinConfigSchema(**base, item="session"))
    got = stack.build(**seeds)
    want = session.build(**{**seeds, "protocol": "session"})
    assert torch.equal(got["observed_contrasts"], want["observed_contrasts"])
    neighbours = got["neighbor_contrasts"]
    assert neighbours.shape == (4, 64, 64)
    assert not torch.equal(neighbours[0], want["observed_contrasts"][0])
    assert (neighbours[0] - want["observed_contrasts"][0]).abs().mean() < 0.2
    with pytest.raises(ValueError, match="neighbor_slices"):
        ScannerTwinConfigSchema(**base, item="stack")
