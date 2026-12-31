"""A bare ReconstructionTrainingStrategy test-pass harness for the line saliency tests.

No model is built: ``__new__`` (as the k-space bridge tests do) plus a mask-conditioned
stand-in generator; only the scoring half of the mixin's ``validation_step`` is stubbed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from spectramr.config.schemas.data import MultiContrastConfigSchema
from spectramr.config.schemas.logging_diagnostics import KSpaceLineSaliencyConfigSchema
from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c
from spectramr.infrastructure.training.strategies.mixins.model_validation import (
    ModelValidationMixin,
)
from spectramr.infrastructure.training.strategies.reconstruction import (
    ReconstructionTrainingStrategy,
)
from spectramr.models.blocks.attention_domains import complex_to_interleaved

H = W = 8


def complex_of(x: torch.Tensor) -> torch.Tensor:
    return torch.complex(x[:, 0::2], x[:, 1::2])


class MaskConditioned(nn.Module):
    """A DC-style stand-in: SENSE-combined zero-filled recon of ``y * mask``, read from the
    measurement and mask kwargs. A mask bit left on the old line hides an added one."""

    def __init__(self) -> None:
        super().__init__()
        self.maps_seen: list[torch.Tensor] = []

    def forward(self, x, kspace_measured=None, mask=None, sensitivity_maps=None):
        n = x.shape[0]
        assert kspace_measured.shape[0] == n and mask.shape[0] == n, "context must ride with copies"
        self.maps_seen.append(sensitivity_maps)
        coils = ifft2c(complex_of(kspace_measured) * mask)
        return complex_to_interleaved((coils * sensitivity_maps.conj()).sum(1, keepdim=True))


def config(axis: int, **knob) -> SimpleNamespace:
    return SimpleNamespace(
        model=SimpleNamespace(
            model_type="saliency_stand_in",
            in_channels=4,
            input_type="kspace",
            output_type="image",
            spatial_dims=2,
            conditioning=None,
        ),
        data=SimpleNamespace(
            dataset_type="kspace",
            multislice_enabled=False,
            processing=SimpleNamespace(enable_kspace_normalization=True),
            coils=SimpleNamespace(processing_mode="none"),
            multi_contrast=MultiContrastConfigSchema(),
            acquisition=SimpleNamespace(phase_encode_axis=axis),
            source=SimpleNamespace(test_index_path="test.json", test_pass="train_end"),
            sampling=SimpleNamespace(patch_size=None),
        ),
        validation=SimpleNamespace(
            export_kspace=False,
            loader=SimpleNamespace(chunk_size=None),
            scoring=SimpleNamespace(
                output_transform=None, recorrupted_inference=None, coil_manifold_projection=False
            ),
            sampling=SimpleNamespace(ensemble_samples=1),
            metrics_transform=None,
        ),
        metrics=None,
        training=SimpleNamespace(),
        undersampling=SimpleNamespace(mask_direction="phase", declares_no_acceleration=True),
        adapters=None,
        optimization=SimpleNamespace(compile=SimpleNamespace(enabled=False)),
        logging=SimpleNamespace(
            diagnostics=SimpleNamespace(
                kspace_line_saliency=KSpaceLineSaliencyConfigSchema(enabled=True, **knob)
            )
        ),
    )


def strategy(config: SimpleNamespace) -> ReconstructionTrainingStrategy:
    s = ReconstructionTrainingStrategy.__new__(ReconstructionTrainingStrategy)
    s.config = config
    s.env = SimpleNamespace(generator=MaskConditioned(), config=config)
    s.state = SimpleNamespace(config=config)
    s.logging_service = None
    s.dc_layer = object()  # the generator owns DC, so validation hands it y, mask and maps
    s.adapter_chains = {}
    return s


def batch(axis: int, n: int = 2) -> dict:
    g = torch.Generator().manual_seed(1)
    maps = torch.randn(n, 2, H, W, generator=g, dtype=torch.complex64)
    maps = maps / maps.abs().pow(2).sum(1, keepdim=True).sqrt()  # S^H S = 1
    image = torch.randn(n, 1, H, W, generator=g, dtype=torch.complex64)
    full = fft2c(image * maps)
    acquired = torch.tensor([1.0, 0, 1, 0, 1, 1, 0, 0])
    shape = [1, 1, 1, 1]
    shape[axis] = 8
    mask = acquired.reshape(shape).expand(n, 1, H, W).contiguous()
    stack = lambda k: torch.stack([k.real, k.imag], 2).reshape(n, 4, H, W)  # noqa: E731
    return {
        "input": stack(full * mask),
        "measured_kspace": stack(full * mask),
        "kspace": stack(full),
        "target": complex_to_interleaved(image),
        "mask": mask,
        "sensitivity_complex": maps,
        "subject_id": ["s1", "s2"],
        "slice_index": torch.tensor([3, 4]),
    }


def direct_errors(batch: dict, axis: int) -> torch.Tensor:
    """Slice 0 recomputed by hand: perturb y and mask, SENSE-combine, magnitude, nrmse."""
    from spectramr.core.metrics.registry import get_metric
    from spectramr.infrastructure.training.kspace_line_saliency import line_facts, perturb_lines

    y, full, mask = (
        complex_of(batch["input"][:1]),
        complex_of(batch["kspace"][:1]),
        batch["mask"][:1],
    )
    acquired = line_facts(mask, axis).acquired
    lines = torch.arange(8)
    ys = perturb_lines(y, full, acquired, lines, axis)
    ms = perturb_lines(mask, torch.ones_like(mask), acquired, lines, axis)
    image = (ifft2c(ys * ms) * batch["sensitivity_complex"][:1].conj()).sum(1, keepdim=True)
    target = batch["target"][:1]
    target = torch.complex(target[:, :1], target[:, 1:]).abs().expand(8, -1, -1, -1)
    return torch.vmap(get_metric("nrmse").compute_metric)(image.abs(), target)


class Loop:
    """Stages the batch with the validation loop's own helpers, then calls validation_step."""

    def __init__(self, strategy, batch):
        self.strategy, self.batch = strategy, batch
        self.staged = None

    def evaluate(self, *, iteration, epoch, csv_file, split):
        from spectramr.pipelines.training.validation.staging import (
            _flatten_validation_fields,
            _stage_validation_batch,
            _unpack_validation_pair,
        )

        config = self.strategy.config
        staged = _stage_validation_batch(dict(self.batch), self.strategy, None)
        _flatten_validation_fields(staged, config, self.strategy)
        x, target = _unpack_validation_pair(self.strategy, staged)
        self.staged = staged
        scored = self.strategy.validation_step(x, target, batch_data=staged, batch_idx=0)
        return {"val_psnr": 20.0, **scored}


@pytest.fixture()
def stub_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mixin's scoring half: one headline number off the tensors it was handed."""

    def scored(self, input_batch, target_batch, **_kw):
        return {"val_target_mean": float(target_batch.abs().mean())}

    monkeypatch.setattr(ModelValidationMixin, "validation_step", scored)
