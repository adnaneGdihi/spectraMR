"""``scan_sum: separable``: one signal per cell for all lines of a spin echo."""

from typing import Any

import pytest
import torch

pytest.importorskip("spectramr_io.patient_twin", reason="needs a spectramr_io with the twins")

from spectramr.config.schemas.data import DataConfigSchema
from spectramr.core.seeding import SeedPlan
from spectramr.data.builders.scanner_twin_route import scanner_twin_datasets
from spectramr.data.plane_spec.scanner_twin_options import scanner_twin_defects

SPIN_ECHO = {"tr_ms": 500, "te_ms": 60}


def _data(**twin: Any) -> Any:
    block = {
        "matrix": 64, "n_coils": 2, "patients": ["brain/healthy"], "fov_mm": {"brain": 30.0},
        "protocols": {"t1w": SPIN_ECHO}, "protocol_of": {"brain": ["t1w"]},
        "train_patients": 1, "probe_patients": 1, "heldout_patients": 1, "epoch_items": 1,
    } | twin  # fmt: skip
    return DataConfigSchema.model_validate({"dataset_type": "scanner_twin", "scanner_twin": block})


def test_it_is_the_default_scan_within_the_spread_of_the_lines(monkeypatch):
    from spectramr_io import scanner_twin as library

    used, scan = [], library.scan

    def spy(*args: Any, **kw: Any) -> Any:
        out = scan(*args, **kw)
        used.append((kw.get("method"), out.method))
        return out

    monkeypatch.setattr(library, "scan", spy)
    built = {s: scanner_twin_datasets(_data(scan_sum=s), SeedPlan(master=7)) for s in _SUMS}
    items = {s: probe[0] for s, (_, probe) in built.items()}
    assert ("separable", "separable") in used and ("auto", "direct") in used
    a, b = items["auto"]["target"], items["separable"]["target"]
    assert not torch.equal(a, b)
    assert (a - b).abs().max() < 1e-4 * a.abs().max()
    digests = {train.evaluation_digest for train, _ in built.values()}
    assert len(digests) == 2


_SUMS = ("auto", "separable")


@pytest.mark.parametrize(
    "twin, cause",
    [
        ({"protocols": {"t1w": SPIN_ECHO | {"b_value": 500}}}, "plain spin echo"),
        (
            {"protocols": {"t1w": {"family": "gradient_echo", "flip_deg": 20} | SPIN_ECHO}},
            "plain spin echo",
        ),
        (
            {"scanners": {"a": {"snr0": {"brain": 9.0}, "concomitant": True}}},
            "played sequence",
        ),
        (
            {"scanners": {"a": {"snr0": {"brain": 9.0}, "errors": {"gradient_scale_error": [0.01, 0, 0]}}}},
            "scaled gradients",
        ),
    ],
)
def test_lines_that_differ_are_refused(twin, cause):
    [(key, message)] = scanner_twin_defects(_data(scan_sum="separable", **twin))
    assert key == "data.scanner_twin.scan_sum" and cause in message


def test_a_plain_spin_echo_is_served():
    assert scanner_twin_defects(_data(scan_sum="separable")) == []
