"""Schedule and acquisition-table binding of DiffusionTrainingStrategy."""

import inspect
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.strategies.loss_folding import (
    fold_skip_set,
    scheduled_overrides,
)
from spectramr.infrastructure.training.strategies.loss_folding_apply import (
    TARGET_ROLE,
    declared_loss_roles,
    fold_builder_image_losses,
)
from spectramr.infrastructure.training.utils.diffusion_mixin import bind_latent_reverse_schedule
from spectramr.models.losses.weights import canonical_loss_name


def _apply_builder_image_losses(
    self,
    pred: torch.Tensor,
    target: torch.Tensor,
    components: dict[str, torch.Tensor],
) -> torch.Tensor | None:
    """Fold the declared target-role image losses onto this strategy's own objective.

    Subclasses that override ``_compute_losses_impl`` bypass the loss computer, so the
    builder's ``losses.image_losses`` reach their objective only through this fold.
    Only enabled ``role: target`` image entries are folded, so k-space or complex terms
    never meet image tensors. Returns ``None`` when no such entry is declared.
    """
    env_losses = getattr(getattr(self, "env", None), "losses", None)
    if not isinstance(env_losses, dict) or not env_losses:
        return None
    roles = declared_loss_roles(self.config)
    image_only = {
        name: module
        for name, module in env_losses.items()
        if roles.get(canonical_loss_name(name)) == TARGET_ROLE
    }
    if not image_only:
        return None
    return fold_builder_image_losses(
        image_only,
        self._weight_table,
        scheduled_overrides(self),
        pred,
        target,
        components,
        inline_managed=fold_skip_set(type(self)),
        iteration=resolve_loop_iteration(self),
    )


def _generator_accepts_time(gen: Any) -> bool:
    """Return ``True`` if the generator's forward accepts a time argument.

    Detect time-conditioning ONCE via signature introspection and dispatch
    the correct 1-arg vs 2-arg call unconditionally. Velocity-field
    subclasses (flow-matching, stochastic-interpolants, Schroedinger-bridge)
    use this instead of ``try: gen(x, t) except TypeError: gen(x)``: a
    genuine ``TypeError`` raised *inside* ``gen.forward`` (a shape/dtype/
    kwarg bug) must propagate, not be silently retried with a different
    signature (pitfall #9).
    """
    fwd = getattr(unwrap_model(gen), "forward", gen)
    try:
        sig = inspect.signature(fwd)
    except (TypeError, ValueError):
        return True
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    return len(positional) >= 2


def _bind_generator_reverse_schedule(self) -> None:
    """Bind a latent-diffusion generator's reverse schedule to the training SSOT.

    ``training.diffusion.{num_timesteps,noise_schedule}`` drives the FORWARD
    process (this strategy's ``q_sample``). ``LatentDiffusionGenerator`` owned a
    SECOND, private schedule (``LatentDiffusionGeneratorConfig.beta_schedule``,
    default ``"linear"``) that no YAML ever wired, and ``sample()`` — the
    validation path — inverted the forward process with it. An arm declaring
    ``noise_schedule: cosine`` therefore trained on a cosine trajectory and
    sampled with linear posterior coefficients: the reverse trajectory diverges
    and the decoded image collapses to ~black (stage-2 LDM shipped train_psnr≈32
    with val_psnr≈6 dB). Re-bind the model to the SSOT so there is one schedule.
    """
    if not self._is_latent_diffusion():
        return

    gen = (
        self.generator_model.module
        if hasattr(self.generator_model, "module")
        else self.generator_model
    )
    if not bind_latent_reverse_schedule(gen, self.scheduler):
        return
    self.logging_service.log_info(
        f"🔗 Reverse schedule bound to training SSOT: "
        f"timesteps={self.num_timesteps}, noise_schedule={self.beta_schedule} "
        f"(betas handed over, not rebuilt)"
    )


def _bind_acquisition_table(self) -> None:
    """Hand ``data.multi_contrast.acquisition_params`` to a generator whose FiLM reads it."""
    gen = (
        self.generator_model.module
        if hasattr(self.generator_model, "module")
        else self.generator_model
    )
    if not getattr(gen, "uses_acquisition_film", False):
        return
    multi_contrast = self.config.data.multi_contrast
    if not multi_contrast.enabled or not multi_contrast.acquisition_params:
        raise ValueError(
            "model.model_kwargs.acquisition_film is on but "
            "data.multi_contrast.acquisition_params is empty or multi_contrast is "
            "disabled, so there is nothing to modulate the contrast embedding with."
        )
    rows = [p.model_dump() for p in multi_contrast.acquisition_params]
    gen.set_acquisition_params(dict(multi_contrast.contrast_map), rows)
    self.logging_service.log_info(
        "🔗 Acquisition FiLM bound: "
        + ", ".join(
            f"{r['name']}=TE{r['TE']:g}/TR{r['TR']:g}/TI{r['TI']:g}/FA{r['FA']:g}" for r in rows
        )
    )


def get_noise_prediction(
    self,
    model_output: torch.Tensor,
    x_t: torch.Tensor,
    timesteps: torch.Tensor,
) -> torch.Tensor:
    """Extract noise prediction from model output.

    For standard diffusion models, the model directly predicts the noise.
    This can be overridden in subclasses for different prediction formats.

    Args:
        model_output: Raw model output from the diffusion model
        x_t: Noisy input at timestep t
        timesteps: Timestep tensor

    Returns:
        Predicted noise tensor

    """
    # For standard diffusion, model output is predicted noise
    return model_output
