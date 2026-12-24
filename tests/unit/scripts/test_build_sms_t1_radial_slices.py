"""The prepared radial slices: disjoint spokes, and a reference that is the object."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
import torch

from spectramr.infrastructure.physics.nufft import dispatch as nufft

_PATH = Path(__file__).parents[3] / "scripts/data/build_sms_t1_radial_slices.py"
_SPEC = importlib.util.spec_from_file_location("build_sms_t1_radial_slices", _PATH)
prep = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(prep)


def test_the_reference_shares_no_spoke_with_the_test_set() -> None:
    test, rest = prep.spoke_sets(38)
    assert not set(test) & set(rest) and set(test) | set(rest) == set(prep.WINDOW)
    assert len(test) == 38 and len(rest) >= prep.NYQUIST_SPOKES
    assert not set(prep.CALIBRATION) & set(prep.WINDOW)
    assert min(rest) < min(test) and max(rest) > max(test)


@pytest.mark.parametrize("spokes", [0, 99])
def test_a_reference_below_nyquist_is_refused(spokes: int) -> None:
    with pytest.raises(ValueError, match="--test-spokes"):
        prep.spoke_sets(spokes)


def test_a_spoke_crosses_zero_at_its_middle_sample() -> None:
    k = prep.radial_trajectory([0, 1], 8).reshape(2, 2, 8)
    assert torch.equal(k[:, :, 4], torch.zeros(2, 2))
    assert k[1, 0, 0] == pytest.approx(-math.pi) and k[0, 0].abs().max() == 0
    step = torch.atan2(k[0, 1, 5], k[1, 1, 5])
    assert math.degrees(step) == pytest.approx(23.63, abs=0.01)


def test_the_item_of_exact_samples_holds_the_object(monkeypatch) -> None:
    size, coils = 64, 4
    monkeypatch.setattr(prep, "SIZE", size)
    row, col = torch.meshgrid(*[torch.arange(size).float()] * 2, indexing="ij")
    image = ((row - 28) ** 2 / 400 + (col - 34) ** 2 / 200 < 1).float()
    image[20:26, 30:38] += 1
    centres = [(0, 0), (0, size), (size, 0), (size, size)]
    maps = torch.stack(
        [torch.exp(-((row - r) ** 2 + (col - c) ** 2) / (2 * size**2)) for r, c in centres]
    ).to(torch.complex64)
    kspace = torch.zeros(coils, prep.WINDOW.stop, 2 * size, dtype=torch.complex64)
    for spokes in (prep.CALIBRATION, prep.WINDOW):
        trajectory = prep.radial_trajectory(list(spokes), 2 * size)
        samples = nufft.forward(nufft.DEFAULT, (maps * image)[None], trajectory)[0]
        kspace[:, list(spokes)] = samples.reshape(coils, len(spokes), 2 * size)
    item = prep.build_slice(kspace, 10)
    assert item["samples"].shape == (coils, 10 * 2 * size)
    spoke = item[prep.DENSITY].reshape(10, -1)[0, size:]
    assert torch.allclose(spoke[2:] / spoke[1], torch.arange(2.0, size), rtol=1e-3)
    truth = image * maps.abs().square().sum(0).sqrt()
    inside = truth > 0
    scale = (item["reference"] * truth).sum() / truth.square().sum()
    error = ((item["reference"] / scale - truth)[inside]).square().sum() / truth.square().sum()
    assert error < 0.02
