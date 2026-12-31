"""The training step of XDiffusionTrainingStrategy: x0-prediction on the noised target."""

from __future__ import annotations

from typing import Any, cast

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.core.step0_probe import report_weighted_terms
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.engine import (
    DeclaredLossComputer,
    LossTerm,
    Prediction,
    PreparedInputs,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    FoldedImageLosses,
    InlineObjectiveMixin,
    declared_losses,
)
from spectramr.infrastructure.training.strategies.loss_folding import scheduled_overrides
from spectramr.infrastructure.training.strategies.mixins.utils import (
    pick_present,
    timestep_kwarg_for,
)
from spectramr.models.losses.computers.base import LossOutput


class DeclaredObjective(FoldedImageLosses):
    """Every declared loss under its bare name, at weight 0 too: it is the whole objective."""

    def compute(  # type: ignore[override]
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        epoch: int = 0,
        iteration: int = 0,
        losses_dict: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> LossOutput:
        total: torch.Tensor | None = None
        components: dict[str, torch.Tensor] = {}
        for name, loss_fn in (losses_dict or {}).items():
            value = loss_fn(pred, target)
            if not isinstance(value, torch.Tensor):
                continue
            weight = self.applied_weight(name, epoch=epoch, iteration=iteration)
            report_weighted_terms({name: (value, weight)})
            components[name] = value.detach()
            total = weight * value if total is None else total + weight * value
        if total is None:
            raise ValueError(
                "X-Diffusion found no declared loss: declare its objective in "
                "losses.image_losses (e.g. {name: l2, weight: 1.0}); the loss SSOT owns it."
            )
        return LossOutput(total=total, components=components)


class XDiffusionStep(InlineObjectiveMixin):
    """Noise the target at a drawn ``t`` and regress it back, conditioned on the source.

    With ``training.diffusion.cross_modal`` the source modality is encoded to ``z_cond`` and
    reaches the generator through its condition kwarg, so the encoder trains. Without that
    block the step is a single-modality denoiser.
    """

    config: Any
    logging_service: Any
    _cosine_alpha_bar: Any
    _require_same_shape: Any
    _declare_model_input: Any
    _resolve_condition_forward_kwarg: Any
    _condition_embedding: Any

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """None: ``losses.image_losses`` owns the whole objective."""
        return ()

    def _step_computer(
        self, terms: tuple[LossTerm, ...]
    ) -> tuple[DeclaredLossComputer, dict[str, Any]]:
        return DeclaredObjective(self._weight_table, scheduled_overrides(self)), declared_losses(
            self
        )

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        source, target = _pair(step)
        if step.epoch == 0:
            self.logging_service.log_info(
                "X-Diffusion model detected - using AMP with FP32 schedule for stability",
                model_type=self.config.model.model_type,
                epoch=step.epoch,
            )
        generator = getattr(self.env, "generator", None)
        if generator is None:
            raise ValueError("X-Diffusion has no generator wired on env")
        diffusion = self.config.training.diffusion
        if diffusion is None or not diffusion.timesteps:
            raise ValueError(
                "XDiffusionTrainingStrategy samples t from training.diffusion.timesteps; "
                "declare the horizon rather than inheriting DDPM's 1000."
            )
        num_timesteps = int(diffusion.timesteps)
        b = target.shape[0]
        t = torch.randint(1, num_timesteps, (b,), device=target.device).long()
        eps = torch.randn_like(target)
        a_bar = self._cosine_alpha_bar(t, num_timesteps).to(target.device)
        a_bar = a_bar.view(b, *([1] * (target.dim() - 1)))
        x_t = a_bar.sqrt() * target + (1.0 - a_bar).sqrt() * eps
        self._declare_noised_target(x_t, target, source)

        gen_forward = getattr(unwrap_model(generator), "forward", generator)
        forward_kwargs = self._condition_kwargs(gen_forward, source, x_t.device)
        time_kwarg = timestep_kwarg_for(gen_forward)
        if time_kwarg is not None:
            forward_kwargs[time_kwarg] = t
        return PreparedInputs(x_t, forward_kwargs=forward_kwargs, batch_context={"target": target})

    def _condition_kwargs(
        self, gen_forward: Any, source: torch.Tensor, device: torch.device
    ) -> dict[str, Any]:
        """The encoded source under the generator's own kwarg; raises when it takes none."""
        encoder = getattr(self, "condition_encoder", None)
        if encoder is None:
            return {}
        cond_kwarg = self._resolve_condition_forward_kwarg(gen_forward)
        z_cond = self._condition_embedding(encoder(source), cond_kwarg)
        return {cond_kwarg: z_cond.to(device)}

    def _declare_noised_target(
        self, x_t: torch.Tensor, target: torch.Tensor, source: torch.Tensor
    ) -> None:
        """Snapshot what the model receives: ``input_prepared`` holds the source instead."""
        self._declare_model_input(
            {"model_input": x_t, "target": target, "input": source},
            # x_t is the target scaled plus noise, so it lives in the target's domain.
            in_kspace_keys=set(),
            extra={
                "model_input_key": "model_input",
                "note": (
                    "X-Diffusion feeds x_t = sqrt(a_bar_t) * x_0 + "
                    "sqrt(1 - a_bar_t) * eps, formed inside this step from the "
                    "TARGET contrast. 'input' is the source modality, which "
                    "reaches the model only as a conditioning embedding "
                    "(z_cond) when cross-modal is enabled -- never as the "
                    "denoised tensor. 'first_steps/input_prepared' is that "
                    "source modality, i.e. PRE-noising and not the model input."
                ),
            },
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        output = self.env.generator(prepared.model_input, **prepared.forward_kwargs)
        if isinstance(output, (tuple, list)):
            output = output[0]
        elif isinstance(output, dict):
            output = pick_present(output.get("output"), output.get("prediction"), output.get("x0"))
        target = prepared.batch_context["target"]
        output = output.to(target.device)
        self._require_same_shape(output, target, "training step")
        return Prediction(output)


def _pair(step: TrainingStepInput) -> tuple[torch.Tensor, torch.Tensor]:
    """(source, target), from the raw batch where the loop passed no tensors."""
    source, target, batch = step.input_batch, step.target_batch, step.extras.get("batch")
    if batch is not None:
        if source is None:
            source = read_batch_field(batch, "input", "input_batch")
        if target is None:
            target = read_batch_field(batch, "target", "target_batch")
    if source is None or target is None:
        raise ValueError(
            "X-Diffusion requires both input and target tensors; "
            f"got input={type(source)}, target={type(target)}"
        )
    return cast(torch.Tensor, source), cast(torch.Tensor, target)
