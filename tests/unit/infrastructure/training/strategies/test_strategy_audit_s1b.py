"""Stub-level checks for the S1 validation-mirrors-training fixes (no model is built)."""

from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies.cross_contrast_kspace_diffusion_strategy import (
    CrossContrastKspaceDiffusionStrategy,
)
from spectramr.infrastructure.training.strategies.diffusion import (
    DiffusionTrainingStrategy,
    XDiffusionTrainingStrategy,
)
from spectramr.infrastructure.training.strategies.flow_matching_strategy import (
    FlowMatchingStrategy,
)
from spectramr.models.reconstruction.unet import UNet


def test_rung_keys_only_when_undersampling_is_declared():
    assert DiffusionTrainingStrategy.validation_emits_rung_keys_only(
        SimpleNamespace(undersampling=object())
    )
    assert not DiffusionTrainingStrategy.validation_emits_rung_keys_only(
        SimpleNamespace(undersampling=None)
    )


def test_x_diffusion_refuses_a_schedule_it_does_not_implement():
    s = object.__new__(XDiffusionTrainingStrategy)
    diffusion = SimpleNamespace(
        noise_schedule="linear", prediction_type="sample", model_fields_set={"noise_schedule"}
    )
    s.config = SimpleNamespace(training=SimpleNamespace(diffusion=diffusion))
    with pytest.raises(Exception, match="cosine"):
        s._refuse_unread_schedule_knobs()
    diffusion.noise_schedule = "cosine"
    s._refuse_unread_schedule_knobs()


def test_x_diffusion_condition_embedding_becomes_tokens_for_a_conditioning_generator():
    s = object.__new__(XDiffusionTrainingStrategy)
    z = torch.rand(2, 5, 16, 16)
    assert s._condition_embedding(z, "conditioning").shape == (2, 64, 5)
    assert s._condition_embedding(z, "cond") is z


def test_hallucination_interval_counts_validation_passes():
    s = object.__new__(DiffusionTrainingStrategy)
    gate = SimpleNamespace(enabled=True, interval_validations=2)
    s.config = SimpleNamespace(
        validation=SimpleNamespace(gates=SimpleNamespace(hallucination_test=gate))
    )
    s._validation_events = 2
    assert s._maybe_hallucination_metrics(None, None, None, None, {}) == {}


def test_x0_pixel_unet_is_marked_as_generating_through_forward():
    assert UNet.generate_is_forward is True


class _VelocityNet(torch.nn.Module):
    def forward(self, x, t):
        return torch.ones_like(x)


def test_flow_matching_validation_integrates_the_velocity_field():
    s = object.__new__(FlowMatchingStrategy)
    s.env = SimpleNamespace(generator=_VelocityNet())
    s._resolve_validation_sampling_steps = lambda: 4
    target = torch.zeros(2, 1, 4, 4)
    out = s._generate_validation_prediction(target, target, None, {}, {"batch_idx": 0})
    # x(1) = x(0) + v * 1 with v = 1: every pixel sits one unit above the noise start.
    assert out.shape == target.shape
    assert abs(float((out - torch.zeros_like(out)).mean()) - 1.0) < 0.5


class _TimeBlind(torch.nn.Module):
    def forward(self, x):
        return x


def test_flow_matching_refuses_a_time_blind_generator():
    s = object.__new__(FlowMatchingStrategy)
    s.env = SimpleNamespace(generator=_TimeBlind())
    s._resolve_validation_sampling_steps = lambda: 4
    target = torch.zeros(1, 1, 4, 4)
    with pytest.raises(ValueError, match="time"):
        s._generate_validation_prediction(target, target, None, {}, {})


class _Bridge(torch.nn.Module):
    def forward(self, x, t):
        return torch.full_like(x, 2.0)


def test_cross_contrast_validation_walks_the_bridge_to_the_destination():
    s = object.__new__(CrossContrastKspaceDiffusionStrategy)
    s.env = SimpleNamespace(generator=_Bridge())
    s.config = SimpleNamespace(model=SimpleNamespace(model_domain="kspace"))
    s._resolve_validation_sampling_steps = lambda: 5
    src = torch.zeros(1, 2, 4, 4)
    out = s._generate_validation_prediction(src, src, None, {"kspace_source": src}, {})
    assert torch.allclose(out, torch.full_like(src, 2.0))


class _PosteriorGen(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seen: dict[str, torch.Tensor] = {}

    def sample(self, measurement, mask):
        self.seen.update(measurement=measurement, mask=mask)
        return torch.zeros(measurement.shape[0], 1, *measurement.shape[-2:])


def _non_cold_posterior_strategy(input_type: str) -> tuple[DiffusionTrainingStrategy, _PosteriorGen]:
    """A non-cold posterior-sampler arm (dds_scorebased_m4raw_r8's shape) with R=8, no forward process."""
    s = object.__new__(DiffusionTrainingStrategy)
    gen = _PosteriorGen()
    s.device = torch.device("cpu")
    s.env = SimpleNamespace(generator=gen)
    s.config = SimpleNamespace(
        training=SimpleNamespace(diffusion=SimpleNamespace(inference_sampler="dds")),
        undersampling=SimpleNamespace(base_acceleration=8.0, center_fraction=0.08),
        data=SimpleNamespace(image_undersampling=False),
        model=SimpleNamespace(input_type=input_type, model_type="score_based_diffusion"),
        validation=SimpleNamespace(loader=SimpleNamespace(chunk_size=2)),
    )
    s.logging_service = SimpleNamespace(log_info=lambda *a, **k: None, log_warning=lambda *a, **k: None)
    return s, gen


def test_non_cold_image_arm_hands_the_posterior_sampler_the_rungs_measurement() -> None:
    s, gen = _non_cold_posterior_strategy("image")
    image = torch.rand(2, 1, 32, 32)
    t = torch.zeros(2, dtype=torch.long)
    kept = {}
    for accel in (2.0, 8.0):
        s._generate_validation_prediction(image, image, t, None, {"batch_idx": 0}, accel=accel)
        assert gen.seen["measurement"].is_complex()
        kept[accel] = gen.seen["mask"].sum()
        unsampled = gen.seen["mask"].expand_as(gen.seen["measurement"]) == 0
        assert gen.seen["measurement"].abs()[unsampled].sum() == 0
    assert kept[2.0] > kept[8.0]


def test_non_cold_kspace_arm_masks_the_loader_kspace_at_the_rung() -> None:
    s, gen = _non_cold_posterior_strategy("kspace")
    ksp = torch.randn(2, 2, 32, 32)
    t = torch.zeros(2, dtype=torch.long)
    s._generate_validation_prediction(ksp, ksp, t, None, {"batch_idx": 0}, accel=4.0)
    mask = gen.seen["mask"]
    assert mask.shape == (2, 1, 32, 32)
    assert torch.equal(gen.seen["measurement"], ksp * mask)
