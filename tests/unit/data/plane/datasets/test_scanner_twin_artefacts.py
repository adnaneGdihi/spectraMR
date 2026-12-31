"""The degradations added to the input k-space. SIMULATED."""

import pytest
import torch

pytest.importorskip("spectramr_io.sequence_encoding", reason="needs a spectramr_io with sequences")

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner


def _item(protocol=None, **preset):
    config = ScannerTwinConfigSchema(
        matrix=32,
        patients=["brain/healthy"],
        protocols={"p": protocol or {"tr_ms": 500, "te_ms": 20}},
        protocol_of={"brain": ["p"]},
        scanners={"a": {"snr0": {"brain": 1e6}, "acceleration": 2.0} | preset},
    )
    return TwinScanner(config).build(
        "p", preset="a", patient_class="brain/healthy", patient_seed=3, item_seed=5, coil_seed=1
    )


@pytest.mark.parametrize("name", ["emi", "spike"])
def test_an_artefact_is_on_the_sampled_lines_of_the_input_only(name):
    plain, item = _item(), _item(artefacts={name: 1.0})
    added = item["measured_kspace"] * item["scale"] - plain["measured_kspace"] * plain["scale"]
    mask = plain["mask"].bool().expand_as(added)
    peak = (plain["measured_kspace"] * plain["scale"]).abs().max()
    assert added[mask].abs().max() > 1e-3 * peak
    assert added[~mask].abs().max() <= 1e-6 * peak
    torch.testing.assert_close(item["target"] * item["scale"], plain["target"] * plain["scale"])
    again = _item(artefacts={name: 1.0})
    assert torch.equal(again["measured_kspace"], item["measured_kspace"])


def test_the_artefacts_are_events_of_the_acquisition():
    """A spike hits few k-space samples; an interference tone is one place along a readout."""
    plain = _item()
    lines = plain["mask"][0, :, 0].bool()
    for name in ("spike", "emi"):
        item = _item(artefacts={name: 0.5})
        added = item["measured_kspace"] * item["scale"] - plain["measured_kspace"] * plain["scale"]
        added = added[0][lines]
        if name == "emi":
            added = torch.fft.ifft(added, dim=-1)
        size = added.abs()
        few = max(1, size.numel() // 5)
        strongest = size.flatten().square().topk(few).values.sum()
        assert strongest > 0.85 * size.square().sum(), name


def test_an_unknown_artefact_or_severity_is_refused():
    with pytest.raises(ValueError, match="artefacts"):
        _item(artefacts={"flow": 0.5})
    with pytest.raises(ValueError, match="severity"):
        _item(artefacts={"emi": 2.0})
