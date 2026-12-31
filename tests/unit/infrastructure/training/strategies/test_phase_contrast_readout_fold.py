"""The readout axis of a phase-contrast volume: folded for the network, kept for the losses."""

import pytest
import torch

from spectramr.data.batch_types import BatchAdapter
from spectramr.infrastructure.physics.fft_ops import sense_adjoint, sense_forward
from spectramr.infrastructure.training.strategies import phase_contrast_readout_fold as fold
from spectramr.infrastructure.training.strategies.phase_contrast_volume_validation import (
    FlowVolumeAccumulator,
)

B, C, E, T, X, H, W = 2, 3, 4, 2, 5, 8, 6


def _generator(kspace, mask, coil_maps):
    assert kspace.ndim == 6 and mask.ndim == 5 and coil_maps.ndim == 4
    return sense_adjoint(kspace, coil_maps[:, :, None, None], mask[:, None])[:, 0]


@pytest.fixture
def batch():
    gen = torch.Generator().manual_seed(0)
    maps = torch.randn(B, C, X, H, W, dtype=torch.complex64, generator=gen)
    maps = maps / maps.abs().square().sum(1, keepdim=True).sqrt()
    images = torch.randn(B, E, T, X, H, W, dtype=torch.complex64, generator=gen)
    mask = torch.ones(B, E, T, 1, H, W)
    kspace = sense_forward(images[:, None], maps[:, :, None, None], mask[:, None])
    extra = {
        "mask": mask, "coil_maps": maps, "image_ref": images, "subject_id": ["a", "b"],
        "voxel_size_mm": torch.ones(B, 3),
    }  # fmt: skip
    return BatchAdapter.from_dict({"input": kspace, "target": images, **extra}), images


@pytest.mark.parametrize("stride", [1, 2, 3, 5])
def test_every_position_is_reconstructed_in_its_place(batch, stride):
    data, images = batch
    torch.testing.assert_close(fold.every_readout(_generator, data, stride), images)


def test_a_step_takes_its_positions_and_the_steps_together_take_all(batch):
    data, images = batch
    seen = []
    for step in range(2):
        part = fold.readouts(data, images, step, 2)
        torch.testing.assert_close(fold.reconstructed(_generator, part), part["reference"])
        seen.append(part["reference"])
    assert [s.shape[-3] for s in seen] == [3, 2]
    torch.testing.assert_close(seen[1], images[..., 1::2, :, :])


def test_a_volume_is_scored_as_the_slices_of_its_subject(batch):
    data, _ = batch
    velocity = torch.randn(B, 3, T, X, H, W)
    fields = {
        "velocity": velocity, "velocity_true": velocity + 1.0,
        "vessel_mask": torch.ones(B, X, H, W), "inlet_mask": None, "outlet_mask": None,
    }  # fmt: skip
    volumes = FlowVolumeAccumulator()
    volumes.add(*fold.volume_rows(data, fields))
    scores = volumes.finalize()  # raises on an incomplete subject
    assert scores["val_velocity_rmse_roi_volume"] == pytest.approx(1.0, abs=1e-5)
