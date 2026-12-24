"""Training, validation and the visual capture take the k-space scale from one owner.

``loader_normalization`` decides whether ``KSpaceNormalizationTransform`` ran on a
batch. Validation used to read the mere presence of ``kspace_scale`` as that proof,
kept a private per-sample 0.99 quantile for the rest, and the visual capture handed
it no batch at all, so an already-normalised batch was divided a second time.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from spectramr.config.schemas.data import DataProcessingConfigSchema
from spectramr.data.batch_types import align_scale_to_batch, read_batch_field
from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec
from spectramr.infrastructure.physics.fft_ops import fft2c
from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
from spectramr.pipelines.training.validation.visual_capture import visual_capture_inputs

COILS = 4


def _processing() -> DataProcessingConfigSchema:
    # The C0 arm's k-space block: image-domain scale measured on the input, linear k-space.
    return DataProcessingConfigSchema(
        enable_kspace_normalization=True,
        enable_log_scaling=False,
        kspace_scale_domain="image",
        kspace_scale_reference="input",
    )


@pytest.fixture
def strategy() -> DiffusionTrainingStrategy:
    s = DiffusionTrainingStrategy.__new__(DiffusionTrainingStrategy)
    s.config = SimpleNamespace(
        data=SimpleNamespace(processing=_processing(), acquisition=None),
        model=SimpleNamespace(in_channels=2 * COILS),
    )
    s.adapter_chains = {}
    s.device = torch.device("cpu")
    s.env = SimpleNamespace(generator=None)
    s.logging_service = MagicMock()
    s._warned_batch_unnormalized = False
    return s


def _raw_kspace(gains: tuple[float, ...]) -> torch.Tensor:
    """``(B, 2C, H, W, 1)`` interleaved multi-coil k-space of a disc, one gain per subject."""
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 16), torch.linspace(-1, 1, 16), indexing="ij")
    disc = ((xx**2 + yy**2) < 0.6).float()
    out = []
    for gain in gains:
        coils = torch.stack([gain * disc * torch.exp(1j * c * xx) for c in range(COILS)])
        k = fft2c(coils.to(torch.complex64))
        inter = torch.empty(2 * COILS, 16, 16, 1)
        inter[0::2, ..., 0], inter[1::2, ..., 0] = k.real, k.imag
        out.append(inter)
    return torch.stack(out)


def _applied_batch() -> dict:
    """What the loader delivers after ``KSpaceNormalizationTransform``: per-subject scale, marker."""
    spec = KSpaceNormalizationSpec.from_data_config(SimpleNamespace(processing=_processing()))
    raw = _raw_kspace((1.0, 37.0))
    normed, scales = zip(
        *(spec.normalize(k, channel_dim=0, reference="input") for k in raw), strict=True
    )
    x = torch.stack(normed)
    return {
        "input": x,
        "target": x.clone(),
        "kspace_scale": torch.stack(scales),
        "kspace_normalized": torch.tensor([True, True]),
    }


def _marked_raw_batch() -> dict:
    x = _raw_kspace((1.0, 37.0))
    return {
        "input": x,
        "target": x.clone(),
        "kspace_scale": torch.ones(2),
        "kspace_normalized": torch.tensor([False, False]),
    }


def _train(strategy, batch):
    """The k-space block of ``DiffusionTrainingStrategy.train_step``."""
    published = read_batch_field(batch, "kspace_scale")
    if strategy._batch_is_already_normalized(batch, published, 6):
        return batch["input"], torch.as_tensor(published)
    inp, _, scale = strategy.apply_kspace_normalization(batch["input"], batch["target"])
    return inp, scale


def _validate(strategy, batch):
    return strategy._prepare_validation_data(
        (batch["input"], batch["target"]), batch["input"], batch["target"], batch
    )


def _flat(x: torch.Tensor) -> torch.Tensor:
    b, c, h, w, d = x.shape
    return x.permute(0, 4, 1, 2, 3).reshape(b * d, c, h, w)


@pytest.mark.parametrize(
    "make_batch", [_applied_batch, _marked_raw_batch], ids=["applied", "marked_raw"]
)
def test_training_and_validation_reach_the_same_scale_and_tensor(strategy, make_batch) -> None:
    batch = make_batch()
    train_input, train_scale = _train(strategy, batch)
    val_input, _, val_scale = _validate(strategy, batch)

    assert torch.equal(
        align_scale_to_batch(train_scale, val_scale.shape[0], field="kspace_scale"), val_scale
    )
    assert torch.equal(_flat(train_input), val_input)


def test_an_applied_batch_is_not_divided_again(strategy) -> None:
    batch = _applied_batch()
    val_input, _, val_scale = _validate(strategy, batch)

    assert torch.equal(val_input, _flat(batch["input"]))
    assert torch.equal(val_scale.flatten(), batch["kspace_scale"])
    strategy.logging_service.log_warning.assert_not_called()


def test_the_visual_capture_renders_the_tensor_validation_scored(strategy) -> None:
    batch = _applied_batch()
    val_input, val_target, _ = _validate(strategy, batch)

    shown_input, shown_target, _ = visual_capture_inputs(
        strategy, batch["input"], batch["target"], batch
    )
    assert torch.equal(shown_input, val_input)
    assert torch.equal(shown_target, val_target)


def test_metrics_refuse_to_find_a_scale_of_their_own() -> None:
    host = MagicMock()
    host.config = SimpleNamespace(data=SimpleNamespace(processing=_processing()))
    host._is_cold_diffusion = MagicMock(return_value=True)
    x = torch.randn(2, 2, 8, 8)
    with pytest.raises(ValueError, match="scale_factor=None"):
        DiffusionTrainingStrategy._compute_validation_metrics(
            host, x, x.clone(), x.clone(), torch.zeros(2), {"kspace_scale": torch.ones(2)}, None
        )
