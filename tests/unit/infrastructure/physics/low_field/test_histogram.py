"""Histogram matching: the brain gets the protocol's quantiles, the order of voxels is kept."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.physics.low_field.histogram import QUANTILES, HistogramStep
from spectramr.infrastructure.physics.low_field.protocols import (
    LOW_FIELD_PROTOCOLS,
    low_field_protocol,
)

PROTOCOL = low_field_protocol("hyperfine_rc8_axial")


@pytest.mark.parametrize("contrast", ["T1w", "T2w"])
def test_the_brain_gets_the_measured_quantiles(contrast):
    volume = 7.0 * torch.rand(4, 60, 60, generator=torch.Generator().manual_seed(0)) ** 2
    brain = torch.zeros_like(volume, dtype=torch.bool)
    brain[:, 10:50, 10:50] = True
    out = HistogramStep(PROTOCOL, contrast)(volume, seed=0, brain=brain)
    want = torch.tensor(PROTOCOL.contrast(contrast).histogram.values)
    got = torch.quantile(out[brain], torch.tensor(QUANTILES))
    assert torch.allclose(got, want, atol=5e-3)
    order = volume.flatten().argsort()
    assert (out.flatten()[order].diff() >= 0).all()


def test_zero_stays_zero_and_nothing_exceeds_the_brightest_brain_voxel():
    volume = torch.linspace(0, 10, 101).reshape(1, 1, 101)
    brain = (volume > 2) & (volume < 6)
    out = HistogramStep(PROTOCOL, "T1w")(volume, seed=0, brain=brain)
    assert float(out[0, 0, 0]) == 0.0
    top = PROTOCOL.contrast("T1w").histogram.values[-1]
    assert float(out.max()) == pytest.approx(top, abs=1e-5)


def test_the_tables_are_rising_and_another_use_is_refused():
    for protocol in LOW_FIELD_PROTOCOLS.values():
        for contrast, fit in protocol.contrasts.items():
            if not fit.histogram.people:
                with pytest.raises(ValueError, match="no measured histogram"):
                    HistogramStep(protocol, contrast)
                continue
            values = torch.tensor(fit.histogram.values)
            assert len(values) == len(QUANTILES) and (values.diff() > 0).all()
    step = HistogramStep(PROTOCOL, "T1w")
    with pytest.raises(ValueError, match="not T2w"):
        step.refuse_use(contrast="T2w", protocol=PROTOCOL.name)
    assert step.stamp()["status"] == "SIMULATED"
