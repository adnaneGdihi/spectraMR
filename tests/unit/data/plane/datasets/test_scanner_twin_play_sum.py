"""``play_sum: tissues``: the same scans as ``cells`` within the library's bound, and off by default.
SIMULATED data."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

pytest.importorskip(
    "spectramr_io.scanner_tissue", reason="needs a spectramr_io that plays by tissue"
)

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.config.schemas.data.scanner_twin_options import stated
from spectramr.data.plane.datasets import _scanner_twin_contrasts
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane_spec.scanner_twin_options import _not_by_tissue

N = 16
ERRORS = {
    "gradient_delay_us": [2.0, -1.0, 1.5],
    "motion": {"kind": "step", "translation_mm": 1.5, "rotation_deg": 1.5},
}
SEEDS = {"patient_seed": 3, "item_seed": 5, "coil_seed": 1, "patient_class": "brain/tumour"}
SNR = {"snr0": {"brain": 20.0}}
GRE = {"family": "gradient_echo", "tr_ms": 100, "te_ms": 6, "flip_deg": 40, "dummies": 8}


def _config(errors: Any = ERRORS, **kw: Any) -> ScannerTwinConfigSchema:
    protocols = {"t1w": {"tr_ms": 3000, "te_ms": 20}, "gre": GRE}
    scanner: dict[str, Any] = {"snr0": {"brain": 20.0}, "acceleration": 2.0} | (
        {"errors": errors} if errors else {}
    )
    base: dict[str, Any] = {
        "matrix": N, "patients": ["brain/tumour"], "protocols": protocols, "item": "session",
        "protocol_of": {"brain": list(protocols)}, "scanners": {"a": scanner},
    }  # fmt: skip
    return ScannerTwinConfigSchema(**(base | kw))


def _item(**kw: Any) -> dict[str, Any]:
    return TwinScanner(_config(**kw)).build("session", preset="a", **SEEDS)


def test_a_session_by_tissue_is_that_by_cells():
    cells, tissues = _item(), _item(play_sum="tissues")
    for key in ("contrast_kspace", "reference_contrasts"):
        want = cells[key]
        off = (tissues[key] - want).abs().amax() / want.abs().amax()
        assert 0 < off < 3e-4, key
    for key in ("contrast_mask", "t1_ms", "error_b0_hz"):
        assert torch.equal(cells[key], tissues[key]), key


def test_contrasts_side_by_side_are_those_in_turn(monkeypatch):
    together = _item(play_sum="tissues")
    monkeypatch.setattr(
        _scanner_twin_contrasts, "_pool", lambda pid: SimpleNamespace(map=map)
    )  # one after the other
    alone = _item(play_sum="tissues")
    assert torch.equal(together["contrast_kspace"], alone["contrast_kspace"])


def test_the_contrasts_of_a_cell_by_cell_play_never_run_together(monkeypatch):
    def refused(pid: int) -> None:
        raise AssertionError("cells plays fill the memory of a GPU")

    monkeypatch.setattr(_scanner_twin_contrasts, "_pool", refused)
    _item(errors=None)


def test_what_a_play_by_tissue_does_not_serve_is_named():
    assert _not_by_tissue(_config()) is None
    spin = {"protocols": {n: {"tr_ms": 3000, "te_ms": t} for n, t in (("t1w", 20), ("gre", 90))}}
    assert "closed form" in str(_not_by_tissue(_config(errors=None, **spin)))
    assert (
        _not_by_tissue(_config(scanners={"a": SNR | {"concomitant": True}}))
        == "scanners.a.concomitant"
    )
    shaded = SNR | {"b1_shading": 0.1, "errors": ERRORS}
    assert "a value per cell" in str(_not_by_tissue(_config(scanners={"a": shaded})))
    profile = ERRORS | {"slice_profile": "bloch"}
    assert "slice_profile" in str(_not_by_tissue(_config(errors=profile)))


def test_the_default_leaves_the_digest_alone_and_the_option_changes_it():
    cells, tissues = stated(_config()), stated(_config(play_sum="tissues"))
    assert "play_sum" not in cells
    assert tissues == cells | {"play_sum": "tissues"}
