"""Regression: ``XDiffusionTrainingStrategy._compute_losses_impl`` must train.

2026-05-31 audit found the X-Diffusion step was a no-op: it called
``generated_output = self.env.generator(input_batch)`` then DISCARDED the
result, and computed the loss as ``loss_fn(target + noise, target)`` — a term
with ZERO gradient w.r.t. any generator parameter. The "forward diffusion" was
plain ``target + noise`` with no schedule and no timestep.

The fix samples a timestep ``t`` and noise ``ε``, forms the cosine-schedule
noised target ``x_t = √ᾱ_t·target + √(1-ᾱ_t)·ε``, passes ``x_t`` through the
generator (with ``t`` if the forward accepts it), and scores the prediction
against the clean target. The KEY property asserted here: the returned total
loss requires grad AND its gradient w.r.t. a generator parameter is nonzero.
"""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.diffusion import (
    XDiffusionTrainingStrategy,
)
from tests.utils.weight_table_stub import weight_table


class _TinyGenerator(nn.Module):
    """1x1 conv x_0-predictor; forward(x) only (no timestep kwarg)."""

    def __init__(self, channels: int = 2) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _TimestepGenerator(nn.Module):
    """x_0-predictor whose forward accepts a ``timesteps`` kwarg."""

    def __init__(self, channels: int = 2) -> None:
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.seen_timesteps: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor | None = None) -> torch.Tensor:
        self.seen_timesteps = timesteps
        return self.conv(x)


def _make_strategy(generator: nn.Module) -> XDiffusionTrainingStrategy:
    """Build a bare strategy with only the attrs ``_compute_losses_impl`` reads."""
    s = object.__new__(XDiffusionTrainingStrategy)
    # The declared objective, as an arm writes it: the loss SSOT owns it (no fallback).
    s.env = types.SimpleNamespace(generator=generator, losses={"l2": nn.MSELoss()})
    s._loss_weight_table = weight_table({"l2": 1.0})
    s.loop_state = LoopState()
    s.config = types.SimpleNamespace(
        training=types.SimpleNamespace(
            diffusion=types.SimpleNamespace(timesteps=50)
        ),
        model=types.SimpleNamespace(model_type="x_diffusion"),
        validation=None,
    )
    s.logging_service = types.SimpleNamespace(log_info=lambda *a, **k: None)
    return s


class TestXDiffusionTrains:
    def test_total_loss_flows_gradient_to_generator(self):
        gen = _TinyGenerator(channels=2)
        s = _make_strategy(gen)

        x = torch.randn(2, 2, 8, 8)
        y = torch.randn(2, 2, 8, 8)
        out = s._compute_losses_impl(input_batch=x, target_batch=y, epoch=1)

        total = out["g_total_loss"]
        assert total.requires_grad, "total loss must require grad (it was detached)"

        param = gen.conv.weight
        grad = torch.autograd.grad(total, param, retain_graph=False)[0]
        assert grad is not None
        # The whole point of the fix: the loss DEPENDS on the generator output,
        # so the gradient w.r.t. a generator weight is nonzero.
        assert torch.linalg.vector_norm(grad).item() > 0.0, (
            "generator gradient is zero — loss does not depend on model output"
        )

    def test_timestep_is_passed_when_forward_accepts_it(self):
        gen = _TimestepGenerator(channels=2)
        s = _make_strategy(gen)

        x = torch.randn(1, 2, 8, 8)
        y = torch.randn(1, 2, 8, 8)
        out = s._compute_losses_impl(input_batch=x, target_batch=y, epoch=0)

        assert gen.seen_timesteps is not None, "timestep tensor never reached forward"
        assert gen.seen_timesteps.shape == (1,)
        # Diffusion timesteps must be in [1, T) — never the degenerate t=0.
        assert int(gen.seen_timesteps.min()) >= 1
        assert out["g_total_loss"].requires_grad

    def test_resolves_dict_batch_via_legacy_kwarg(self):
        gen = _TinyGenerator(channels=1)
        s = _make_strategy(gen)

        x = torch.randn(2, 1, 8, 8)
        y = torch.randn(2, 1, 8, 8)
        batch = {"input": x, "target": y}
        # Legacy calling convention: batch dict arrives via kwargs only.
        out = s._compute_losses_impl(epoch=1, batch=batch)

        total = out["g_total_loss"]
        grad = torch.autograd.grad(total, gen.conv.weight)[0]
        assert torch.linalg.vector_norm(grad).item() > 0.0

    def test_resolves_training_batch_via_legacy_kwarg(self):
        # The training loop hands strategies a TrainingBatch, not a dict.
        from spectramr.data.batch_types import BatchAdapter

        gen = _TinyGenerator(channels=1)
        s = _make_strategy(gen)
        batch = BatchAdapter.from_dict(
            {"input": torch.randn(2, 1, 8, 8), "target": torch.randn(2, 1, 8, 8)}
        )
        out = s._compute_losses_impl(epoch=1, batch=batch)

        grad = torch.autograd.grad(out["g_total_loss"], gen.conv.weight)[0]
        assert torch.linalg.vector_norm(grad).item() > 0.0


class TestModelInputContract:
    """Non-negotiable 14 — the *opposite* polarity to the diffusion family.

    ``XDiffusionTrainingStrategy`` extends ``BaseTrainingStrategy``, **not**
    ``DiffusionTrainingStrategy``, so it inherited the default
    ``snapshot_prepared_is_model_input = True`` — asserting that
    ``first_steps/input_prepared`` IS the model input. Its own docstring says
    otherwise: the UNet is fed ``x_t``, the noised TARGET contrast, while
    ``input_prepared`` holds the SOURCE modality. The source reaches the model
    only as a conditioning embedding, and on an unconditioned arm not at all.

    So the base captured the source contrast and labelled it "the model input".
    A reader comparing that snapshot against the prediction would be comparing
    two different contrasts (facade, pitfall #16).
    """

    def test_declares_the_noised_target_the_unet_actually_receives(self, declared):
        gen = _TimestepGenerator(channels=2)
        s = _make_strategy(gen)

        x = torch.randn(2, 2, 8, 8)  # source modality
        y = torch.randn(2, 2, 8, 8)  # target contrast
        s._compute_losses_impl(input_batch=x, target_batch=y, epoch=1)

        assert declared() is not None
        tensors, extra, in_kspace_keys = declared()

        # The declared input is the noised TARGET, not the source modality --
        # which is exactly what the inherited `True` got wrong.
        assert not torch.equal(tensors["model_input"], x)
        assert not torch.equal(tensors["model_input"], y)
        assert torch.equal(tensors["input"], x)
        assert torch.equal(tensors["target"], y)
        assert extra["model_input_key"] == "model_input"
        assert in_kspace_keys == set(), "must be explicit, not None"

    def test_declared_input_is_the_tensor_the_generator_saw(self, declared):
        """Pin the declaration to the forward call, not merely to `x_t`.

        The generator is invoked several lines below the declaration, through a
        kwarg-resolution path that can rebind its argument. Recording what the
        module received is the only assertion that survives that.
        """
        seen: dict = {}

        class _RecordingGen(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(2, 2, kernel_size=1)

            def forward(self, x: torch.Tensor, timesteps=None) -> torch.Tensor:
                seen["x"] = x
                return self.conv(x)

        gen = _RecordingGen()
        s = _make_strategy(gen)
        s._compute_losses_impl(
            input_batch=torch.randn(1, 2, 8, 8),
            target_batch=torch.randn(1, 2, 8, 8),
            epoch=0,
        )

        tensors, _extra, _keys = declared()
        assert torch.equal(tensors["model_input"], seen["x"])


def test_hand_summed_env_losses_are_reported_and_sum_to_the_loss(tmp_path) -> None:
    from spectramr.infrastructure.training.gradient_conflict import GradientConflict

    gen = _TinyGenerator(channels=2)
    s = _make_strategy(gen)
    s.env.losses = {"l1": nn.L1Loss(), "mse": nn.MSELoss()}
    s._loss_weight_table = weight_table({"l1": 1.0, "mse": 0.5})
    rec = GradientConflict(tmp_path, 1)
    with rec.step(0):
        out = s._compute_losses_impl(
            input_batch=torch.randn(2, 2, 8, 8), target_batch=torch.randn(2, 2, 8, 8), epoch=1
        )
        rec.after_closure(
            name="generator", model=gen, loss=out["g_total_loss"], scaler=None, global_step=0
        )
    [row] = rec.path.read_text().splitlines()[1:]
    assert row.split(",")[2:4] == ["l1", "mse"]


class _VolumeGenerator(nn.Module):
    """Maps a 4D slice to a 5D volume, as XDiffusionGenerator does."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(1, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.unsqueeze(2).expand(-1, -1, 4, -1, -1))


def test_slice_to_volume_generator_raises_a_clear_error_in_training_and_validation() -> None:
    from spectramr.domain.exceptions import ConfigurationError

    s = _make_strategy(_VolumeGenerator())
    with pytest.raises(ConfigurationError, match="same-dimension denoiser"):
        s._compute_losses_impl(
            input_batch=torch.randn(1, 1, 8, 8), target_batch=torch.randn(1, 1, 8, 8), epoch=1
        )
    s.condition_encoder = None
    with pytest.raises(ConfigurationError, match="validation"):
        s._validation_generator_forward(torch.randn(1, 1, 8, 8))


def test_cross_modal_block_is_validated_and_read() -> None:
    from pydantic import ValidationError

    from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

    cfg = DiffusionTrainingConfigSchema(
        cross_modal={"source_modality": "ulf", "target_modalities": ["hf", "t2"]}
    )
    block = XDiffusionTrainingStrategy._cross_modal_block(
        types.SimpleNamespace(training=types.SimpleNamespace(diffusion=cfg))
    )
    assert block["condition_embedding_dim"] == 64 and block["source_modality"] == "ulf"
    with pytest.raises(ValidationError):
        DiffusionTrainingConfigSchema(cross_modal={"condition_encoder": "mlp"})
    with pytest.raises(ValidationError):
        DiffusionTrainingConfigSchema(cross_modal={"typo": 1})


class _ConstantX0(nn.Module):
    """A perfect x0-predictor for one fixed clean image; counts its calls."""

    def __init__(self, clean: torch.Tensor) -> None:
        super().__init__()
        self.clean = clean
        self.calls = 0

    def forward(self, x: torch.Tensor, timesteps: torch.Tensor | None = None) -> torch.Tensor:
        self.calls += 1
        return self.clean.expand_as(x)


def _validation_strategy(gen: nn.Module, steps: int | None, timesteps: int = 50):
    s = _make_strategy(gen)
    s.config.training.diffusion = types.SimpleNamespace(timesteps=timesteps, sampling_steps=None)
    s.config.validation = types.SimpleNamespace(sampling=types.SimpleNamespace(steps=steps))
    s.condition_encoder = None
    return s


def test_validation_ddim_chain_lands_on_the_x0_prediction_and_honours_the_declared_steps() -> None:
    clean = torch.randn(1, 2, 8, 8)
    gen = _ConstantX0(clean)
    out = _validation_strategy(gen, steps=5)._validation_generator_forward(torch.zeros(2, 2, 8, 8))
    assert gen.calls == 5
    assert torch.allclose(out, clean.expand(2, -1, -1, -1), atol=1e-2)


def test_validation_ddim_runs_the_full_chain_when_no_step_count_is_declared() -> None:
    gen = _ConstantX0(torch.zeros(1, 2, 8, 8))
    _validation_strategy(gen, steps=None)._validation_generator_forward(torch.zeros(1, 2, 8, 8))
    assert gen.calls == 49


def test_validation_draw_is_seeded_and_leaves_the_training_rng_untouched() -> None:
    gen = _TimestepGenerator(channels=2)
    s = _validation_strategy(gen, steps=4)
    x = torch.zeros(1, 2, 8, 8)
    torch.manual_seed(7)
    before = torch.get_rng_state()
    a = s._validation_generator_forward(x)
    assert torch.equal(torch.get_rng_state(), before)
    torch.manual_seed(99)
    b = s._validation_generator_forward(x)
    assert torch.equal(a, b)


def test_validation_draw_differs_across_batch_indices() -> None:
    s = _validation_strategy(_TimestepGenerator(channels=2), steps=4)
    x = torch.zeros(1, 2, 8, 8)
    assert not torch.equal(
        s._validation_generator_forward(x, 0), s._validation_generator_forward(x, 1)
    )
    assert torch.equal(s._validation_generator_forward(x, 3), s._validation_generator_forward(x, 3))


def test_no_declared_loss_is_refused_not_defaulted() -> None:
    """PLANTED: an empty `env.losses` used to train a hidden L2 at weight 1.0 (rule 3)."""
    s = _make_strategy(nn.Conv2d(1, 1, 3, padding=1))
    s.env.losses = {}
    x = torch.randn(2, 1, 8, 8)
    with pytest.raises(ValueError, match="no declared loss"):
        s._compute_losses_impl(input_batch=x, target_batch=x.clone(), epoch=1)
