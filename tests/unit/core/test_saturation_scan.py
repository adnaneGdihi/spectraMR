"""``data.scanner_twin.saturation`` in the library's terms: every knob reaches it."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("spectramr_io.saturation_scan", reason="needs a spectramr_io with saturation")

from spectramr.config.schemas.data.scanner_twin_saturation import ScannerTwinSaturationSchema
from spectramr.core.saturation_scan import GROWTH, Growth, library, pools_of, scan_of

TRAIN = {"b1_ut": 1.5, "pulse_ms": 9.0, "pulses": 3, "gap_ms": 2.0, "shape": "gaussian",
         "delay_ms": 1.0}  # fmt: skip


@pytest.mark.parametrize(
    "scan",
    [
        {"kind": "magnetisation_transfer", "offset_hz": 1500.0},
        {"kind": "cest", "offsets_ppm": (3.5, 300.0)},
    ],
)
def test_every_option_of_the_scan_reaches_the_library(scan):
    row = ScannerTwinSaturationSchema(scan=scan, train=TRAIN, solutes=[], target="series")
    scans = library("saturation_scan")
    found = scan_of(scans, row)
    assert found.pop("train") == scans.SaturationTrain(**TRAIN)
    assert found == {name: value for name, value in scan.items() if name != "kind"}


def test_the_pools_of_a_grown_tumour_follow_the_blend_of_its_t1():
    """The library blends T1 by the density and steps the labels; the pools take the blend."""
    from spectramr_io import patient_twin, tumour_growth

    maps = patient_twin.render_patient(
        patient_twin.PatientSpec("brain", "healthy", 0), matrix=64, fov_mm=224.0, field_t=3.0
    )
    white = maps.labels == maps.label_names.index("white_matter")
    density = torch.zeros_like(maps.pd)
    density[white] = torch.linspace(-0.1, 1, int(white.sum())).clamp_min(0)
    grown = tumour_growth.with_tumour(maps, density, visible=0.2)
    grown = tumour_growth.label_compartments(grown, density)
    row = ScannerTwinSaturationSchema(
        scan={"kind": "magnetisation_transfer", "offset_hz": 1500.0}, train=TRAIN,
        solutes=["amide"], target="series",
    )  # fmt: skip
    stepped = pools_of(grown, row)
    blended = pools_of(
        replace(grown, record={**grown.record, GROWTH: Growth(density, maps.labels)}), row
    )
    clean = density == 0
    assert torch.equal(blended.values[:, clean], stepped.values[:, clean])
    assert len(stepped.values[0, white].unique()) == 3  # tumour rim and core share a value
    knots = tumour_growth.DENSITY_KNOTS
    pure = [pools_of(maps, row).values[0, white][0]]
    pure += [
        stepped.values[0, grown.labels == grown.label_names.index(n)][0]
        for n in ("oedema", "tumour_rim", "tumour_core")
    ]
    checked = 0
    for low, high, a, b in zip(knots[:-1], knots[1:], pure[:-1], pure[1:], strict=True):
        cells = white & (density > low) & (density < high)
        t = (density[cells] - low) / (high - low)
        assert torch.allclose(blended.values[0, cells], a * (b / a) ** t, rtol=1e-4)
        # The share of T1 at the same cells: its ends are its extremes between the knots.
        ends = [grown.t1_ms[white & (density - at).abs().le(0.004)].median() for at in (low, high)]
        share = (grown.t1_ms[cells] / ends[0]).log() / (ends[1] / ends[0]).log()
        if low > 0:  # below, the host's own T1 varies
            assert torch.allclose(share, t, atol=0.08)
        checked += int(cells.sum())
    assert checked > 500
