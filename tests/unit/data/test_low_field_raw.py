"""Raw 3-D scans: the lines land where they were acquired, and the noise is the one put in."""

from typing import Any

import numpy as np
import pytest
import torch

from spectramr.data.low_field_raw import grid_lines, noise_over_level, reconstruct
from spectramr.data.readers import RawRecord
from spectramr.infrastructure.physics.fft_ops import fftnc

SHAPE = (38, 136, 150)  # slice, phase encode 1, readout


def _record(kspace, keep):
    e2, e1 = keep.nonzero(as_tuple=True)
    order = torch.randperm(len(e1), generator=torch.Generator().manual_seed(0))
    attrs: Any = {
        "kspace_encode_step_1": np.asarray(e1[order], dtype=np.uint16),
        "kspace_encode_step_2": np.asarray(e2[order], dtype=np.uint16),
    }
    return RawRecord(array=kspace[e2, e1][order][:, None], attrs=attrs)


def _head(value=4.0):
    """``[slice, readout, E1]``: a bright off-centre block that leaves the corners empty."""
    image = torch.zeros(38, 150, 136)
    image[1:22, 35:115, 40:110] = value
    return image


def test_an_image_survives_its_own_acquisition():
    image = _head()
    image[3, 40, 45] = 9.0
    kspace = fftnc(image.transpose(1, 2).flip(0).to(torch.complex64), (-3, -2, -1))
    keep = torch.ones(SHAPE[:2], dtype=torch.bool)
    lines, acquired = grid_lines(_record(kspace, keep), SHAPE)
    assert bool(acquired.all())
    assert torch.allclose(reconstruct(lines).abs(), image, atol=1e-4)
    keep[5, 7] = False
    lines, acquired = grid_lines(_record(kspace, keep), SHAPE)
    assert torch.equal(acquired, keep) and not bool(lines[5, 7].any())


def test_lines_that_do_not_fit_raise():
    keep = torch.ones(SHAPE[:2], dtype=torch.bool)
    record = _record(torch.zeros(SHAPE, dtype=torch.complex64), keep)
    with pytest.raises(ValueError, match="encode steps"):
        grid_lines(record, (38, 100, 150))
    with pytest.raises(ValueError, match="expected"):
        grid_lines(record, (38, 136, 128))
    record.attrs["kspace_encode_step_1"][0] = record.attrs["kspace_encode_step_1"][1]
    record.attrs["kspace_encode_step_2"][0] = record.attrs["kspace_encode_step_2"][1]
    with pytest.raises(ValueError, match="more than once"):
        grid_lines(record, SHAPE)


def test_the_noise_and_its_correlation_are_measured():
    g = torch.Generator().manual_seed(1)
    white = torch.complex(*(torch.randn(38, 151, 136, generator=g) for _ in range(2)))
    along_rows = (white[:, 1:] + white[:, :-1]) / 2**0.5
    measured = noise_over_level(_head() + 0.2 * along_rows, (5.0, 1.5, 1.5))
    assert measured["variance"] == pytest.approx((0.2 / 4.0) ** 2, rel=0.05)
    assert measured["level"] == pytest.approx(4.0, rel=0.01)
    assert measured["row"][:3] == pytest.approx([1.0, 0.5, 0.0], abs=0.04)
    assert measured["column"][1] == pytest.approx(0.0, abs=0.04)
    assert measured["slice"] == pytest.approx([1.0, 0.0], abs=0.04)
