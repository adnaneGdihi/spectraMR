"""``AcquiredMeasurement``: an acquired scan served as its own measurement (CPU, synthetic).

The mask must be exactly the lines the file acquired, along the declared phase-encode axis,
and ``y`` the file's k-space unchanged; nothing is invented, and the refusals name the cause.
"""

from __future__ import annotations

import pytest
import torch

import spectramr.data.plane as tio
from spectramr.data.plane.project.acquired_measurement import AcquiredMeasurement

COILS, W, H, D = 3, 16, 12, 2


def _interleaved(kspace: torch.Tensor) -> torch.Tensor:
    """``(C, W, H, D)`` complex -> the subject builder's ``(2C, W, H, D)`` Re/Im interleave."""
    return torch.view_as_real(kspace).permute(0, 4, 1, 2, 3).reshape(-1, *kspace.shape[1:])


def _acquired(pe_axis: int, keep: list[int], seed: int = 0) -> torch.Tensor:
    """Complex ``(C, W, H, D)`` k-space zero off the ``keep`` lines of the phase-encode axis."""
    g = torch.Generator().manual_seed(seed)
    kspace = torch.randn(COILS, W, H, D, generator=g, dtype=torch.complex64)
    dim = 2 if pe_axis == -1 else 1  # plane (W, H): -1 -> H, -2 -> W
    lines = torch.zeros(kspace.shape[dim], dtype=torch.bool)
    lines[keep] = True
    shape = [1, 1, 1, 1]
    shape[dim] = -1
    return kspace * lines.view(shape)


def _subject(kspace: torch.Tensor) -> tio.Subject:
    image = tio.ScalarImage(tensor=_interleaved(kspace))
    subject = tio.Subject(kspace=image, input=image, target=tio.ScalarImage(tensor=image.data))
    subject["file_id"] = "2022061003_T101"
    return subject


@pytest.mark.parametrize("pe_axis", [-1, -2])
def test_the_mask_is_the_file_s_acquired_lines_and_y_is_the_file(pe_axis):
    keep = [0, 3, 5, 6, 7, 9]
    kspace = _acquired(pe_axis, keep)
    served = AcquiredMeasurement(pe_axis)(_subject(kspace))

    mask = served["mask"].data
    assert mask.shape == (1, W, H, D) and mask.dtype == torch.float32
    lines = mask[0, :, :, 0].amax(dim=0 if pe_axis == -1 else 1) > 0
    assert torch.nonzero(lines).flatten().tolist() == keep
    # Constant along the readout: a line is acquired whole.
    readout = mask[0, :, :, 0].amin(dim=0 if pe_axis == -1 else 1)
    assert torch.equal(readout > 0, lines)
    assert torch.equal(served["measured_kspace"].data, _interleaved(kspace))
    assert torch.equal(served["input"].data, _interleaved(kspace))
    # y = mask * y: data consistency would touch acquired locations only.
    y = served["measured_kspace"].data
    assert torch.equal(y * mask, y)


def test_each_slice_keeps_its_own_lines():
    kspace = _acquired(-1, list(range(H)))
    kspace[..., 4, 1] = 0  # slice 1 skipped line 4
    mask = AcquiredMeasurement(-1)(_subject(kspace))["mask"].data
    assert bool(mask[0, :, 4, 0].all()) and not bool(mask[0, :, 4, 1].any())


def test_an_undeclared_phase_encode_axis_is_refused():
    with pytest.raises(ValueError, match=r"data\.acquisition\.phase_encode_axis"):
        AcquiredMeasurement(None)


def test_an_empty_slice_is_refused():
    kspace = _acquired(-1, [1, 2])
    kspace[..., 0] = 0
    with pytest.raises(ValueError, match="acquired no phase-encode line"):
        AcquiredMeasurement(-1)(_subject(kspace))


def test_a_readout_axis_declared_as_phase_encode_is_refused():
    kspace = _acquired(-2, [0, 2, 4, 8])  # lines skipped along W (-2); H fully read
    with pytest.raises(ValueError, match="declared phase-encode axis is the readout"):
        AcquiredMeasurement(-1)(_subject(kspace))


def test_a_combined_image_is_refused():
    subject = tio.Subject(kspace=tio.ScalarImage(tensor=torch.ones(1, W, H, D)))
    with pytest.raises(ValueError, match="odd count"):
        AcquiredMeasurement(-1)(subject)


def test_the_record_says_there_is_no_ground_truth():
    record = AcquiredMeasurement(-2).applied_record()
    assert record["phase_encode_axis"] == "-2"
    assert "not ground truth" in record["target"]
    assert record["retrospective_undersampling"].startswith("none")
