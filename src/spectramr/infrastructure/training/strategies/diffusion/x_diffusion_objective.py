"""Training objective and validation forward of XDiffusionTrainingStrategy."""

import itertools
import math
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.core.step0_probe import report_weighted_terms
from spectramr.data.batch_types import read_batch_field
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.mixins.utils import pick_present
from spectramr.infrastructure.training.strategies.validation_rng import fixed_validation_draws
from spectramr.models.diffusion.reverse_path import resolve_reverse_steps


def _require_same_shape(prediction: torch.Tensor, reference: torch.Tensor, where: str) -> None:
    """The x0-predictor must return the tensor it was fed in shape; a 2D<->3D generator cannot."""
    if tuple(prediction.shape) != tuple(reference.shape):
        raise ConfigurationError(
            f"X-Diffusion {where}: the generator returned {tuple(prediction.shape)} for a "
            f"{tuple(reference.shape)} input. The diffusion loss and reverse chain need an "
            "x0-prediction of the input's own shape; XDiffusionGenerator maps a 4D slice to a "
            "5D volume (and back), so pair it with a same-dimension denoiser instead."
        )


def _validation_generator_forward(
    self, input_batch: torch.Tensor, batch_idx: int | None = None
) -> Any:
    """Sample the target from noise, conditioned on the source, as training fits it.

    Training noises the TARGET on the cosine ᾱ schedule and regresses x0 given the
    source embedding and t; validation therefore runs the deterministic (DDIM) chain of
    that same x0-predictor.
    """
    generator = self.env.generator
    gen_forward = getattr(unwrap_model(generator), "forward", generator)
    num_timesteps = int(self.config.training.diffusion.timesteps)
    from spectramr.infrastructure.training.strategies.mixins.utils import timestep_kwarg_for

    time_kwarg = timestep_kwarg_for(gen_forward)
    kwargs: dict[str, Any] = {}
    encoder = getattr(self, "condition_encoder", None)
    if encoder is not None:
        cond_kwarg = self._resolve_condition_forward_kwarg(gen_forward)
        kwargs[cond_kwarg] = self._condition_embedding(encoder(input_batch), cond_kwarg)
    val = self.config.validation
    diff = self.config.training.diffusion
    steps = resolve_reverse_steps(
        val.sampling.steps if val is not None else None,
        getattr(diff, "sampling_steps", None),
        num_timesteps,
    )
    # Descending DDIM grid ending at t=0; the full chain when no step count is declared.
    count = num_timesteps - 1 if steps is None else max(1, min(int(steps), num_timesteps - 1))
    grid = torch.linspace(num_timesteps - 1, 0, count + 1).round().long().tolist()
    view = (-1, *([1] * (input_batch.dim() - 1)))
    with fixed_validation_draws(input_batch.device, batch_idx):
        x = torch.randn_like(input_batch)
        batch = x.shape[0]
        for step, prev in itertools.pairwise(grid):
            t = torch.full((batch,), step, device=x.device, dtype=torch.long)
            call = dict(kwargs)
            if time_kwarg is not None:
                call[time_kwarg] = t
            x0 = generator(x, **call)
            if isinstance(x0, (tuple, list)):
                x0 = x0[0]
            self._require_same_shape(x0, x, "validation")
            ab = self._cosine_alpha_bar(t, num_timesteps).to(x.device).view(view)
            t_prev = torch.full_like(t, prev)
            ab_prev = self._cosine_alpha_bar(t_prev, num_timesteps).to(x.device).view(view)
            eps = (x - ab.sqrt() * x0) / (1.0 - ab).sqrt()
            x = ab_prev.sqrt() * x0 + (1.0 - ab_prev).sqrt() * eps
    return x


def _cosine_alpha_bar(t: torch.Tensor, num_timesteps: int, s: float = 0.008) -> torch.Tensor:
    """Cumulative product ᾱ_t for a Nichol-Dhariwal cosine schedule.

    Returns ᾱ_t ∈ (0, 1] per element of ``t`` (continuous fraction
    ``t / num_timesteps``). Self-contained so the strategy needs no
    precomputed buffer table (it is not an ``nn.Module``).
    """
    f0 = math.cos(s / (1.0 + s) * math.pi / 2.0) ** 2
    frac = (t.float() / float(num_timesteps)).clamp(0.0, 1.0)
    f_t = torch.cos((frac + s) / (1.0 + s) * math.pi / 2.0) ** 2
    return (f_t / f0).clamp(1e-4, 1.0)


def _compute_losses_impl(
    self,
    input_batch: torch.Tensor | None = None,
    target_batch: torch.Tensor | None = None,
    epoch: int = 0,
    **kwargs: Any,
) -> dict[str, torch.Tensor]:
    """
    Compute losses for X-Diffusion training step with AMP support.

    Real denoising-diffusion training step (replaces the prior no-op that
    discarded the generator output and regressed ``target + noise`` onto
    ``target`` — a loss with zero gradient to the model). Here we:

    1. Sample a timestep ``t`` and Gaussian noise ``ε``.
    2. Form the noised target ``x_t = √ᾱ_t·x_0 + √(1-ᾱ_t)·ε`` using a
       cosine ``ᾱ_t`` schedule (no precomputed buffer — the strategy is
       not an ``nn.Module``).
    3. Pass ``x_t`` (and ``t`` if the generator's ``forward`` accepts a
       ``timesteps``/``time`` kwarg) through ``self.env.generator`` to get
       an ``x_0``-prediction.
    4. Score the prediction against the clean target via the declared losses
       (none declared raises). The loss now depends on the generator output, so
       ``loss.backward()`` yields a nonzero generator gradient.

    Cross-modal conditioning: when ``training.diffusion.cross_modal`` is
    enabled (see the class docstring / ``_setup_cross_modal_conditioning``),
    the source modality ``input_batch`` is encoded to ``z_cond`` by the
    strategy-owned condition encoder and fed to the generator's ``forward``
    via its condition kwarg — so the prediction (and therefore the loss)
    depends on ``input_batch``, and the encoder's parameters receive
    gradient. When the block is absent the strategy degrades to a plain
    single-modality denoiser and ``input_batch`` is used only for batch
    resolution (no unread/unbacked knob is advertised).

    Args:
        input_batch: Low-resolution / source-modality input tensor batch.
        target_batch: High-resolution / target-contrast tensor batch.
        epoch: Current epoch index.
        **kwargs: Additional optional context (``batch``, ``step``, ...).

    Returns:
        Dictionary of loss tensors.
    """
    epoch = kwargs.get("epoch", epoch)
    # Resolve the real training iteration so the spatial-loss warm-up gate in
    # ``_get_loss_weight`` actually engages. The base train loop threads the
    # step under ``iteration`` (see the base diffusion strategy, which reads
    # ``kwargs.get("iteration", 0)``); ``step`` is accepted as a synonym. With
    # no iteration the gate defaults to 1_000_000 and is permanently bypassed.
    iteration = int(kwargs.get("iteration", kwargs.get("step", 0)) or 0)

    legacy_batch = kwargs.get("batch")
    if legacy_batch is not None:
        # Legacy calling convention: the batch arrives whole, via kwargs.
        if input_batch is None:
            input_batch = read_batch_field(legacy_batch, "input", "input_batch")
        if target_batch is None:
            target_batch = read_batch_field(legacy_batch, "target", "target_batch")
    if input_batch is None or target_batch is None:
        raise ValueError(
            "X-Diffusion requires both input and target tensors; "
            f"got input={type(input_batch)}, target={type(target_batch)}"
        )

    # Log AMP usage for diffusion models
    if epoch == 0:
        self.logging_service.log_info(
            "X-Diffusion model detected - using AMP with FP32 schedule for stability",
            model_type=self.config.model.model_type,
            epoch=epoch,
        )

    generator = getattr(self.env, "generator", None)
    if generator is None:
        raise ValueError("X-Diffusion has no generator wired on env")

    # --- Forward diffusion: noise the clean target at timestep t ---------
    _diff = self.config.training.diffusion
    if not getattr(_diff, "timesteps", None):
        raise ValueError(
            "XDiffusionTrainingStrategy samples t from training.diffusion.timesteps; "
            "declare the horizon rather than inheriting DDPM's 1000."
        )
    num_timesteps = int(_diff.timesteps)
    b = target_batch.shape[0]
    t = torch.randint(1, num_timesteps, (b,), device=target_batch.device).long()
    eps = torch.randn_like(target_batch)

    a_bar = self._cosine_alpha_bar(t, num_timesteps).to(target_batch.device)
    # Broadcast ᾱ_t over (C, H, W[, D]) — keep batch dim, unsqueeze rest.
    view = [b] + [1] * (target_batch.dim() - 1)
    sqrt_ab = a_bar.sqrt().view(view)
    sqrt_1m_ab = (1.0 - a_bar).sqrt().view(view)
    x_t = sqrt_ab * target_batch + sqrt_1m_ab * eps

    # The UNet is fed the NOISED target, formed on the line above and never
    # leaving this method. ``first_steps/input_prepared`` holds the source
    # modality, so without this the only visible "input" is the tensor the
    # model does not receive -- the exact reading the contract exists to
    # prevent (non-negotiable 14).
    self._declare_model_input(
        {"model_input": x_t, "target": target_batch, "input": input_batch},
        # Explicit and empty: the canonical keys are unioned in from the
        # config SSOT for a k-space arm, which is correct here -- x_t is
        # target_batch scaled plus noise, so it lives in the target's domain.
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

    # --- Model prediction (x_0-prediction); pass t if forward accepts it -
    from spectramr.infrastructure.training.strategies.mixins.utils import timestep_kwarg_for

    gen_forward = getattr(unwrap_model(generator), "forward", generator)

    # Cross-modal conditioning: encode the source modality and thread the
    # embedding through the generator so the prediction depends on it. The
    # condition kwarg is resolved once, here, raising if cross-modal is
    # enabled but the generator accepts none of the recognized kwargs (#9).
    gen_kwargs: dict[str, Any] = {}
    encoder = getattr(self, "condition_encoder", None)
    if encoder is not None:
        cond_kwarg = self._resolve_condition_forward_kwarg(gen_forward)
        z_cond = self._condition_embedding(encoder(input_batch), cond_kwarg)
        if z_cond.device != x_t.device:
            z_cond = z_cond.to(x_t.device)
        gen_kwargs[cond_kwarg] = z_cond

    time_kwarg = timestep_kwarg_for(gen_forward)
    call_kwargs = dict(gen_kwargs)
    if time_kwarg is not None:
        call_kwargs[time_kwarg] = t
    prediction = generator(x_t, **call_kwargs)

    # Models may return tuples/dicts; take the primary tensor.
    if isinstance(prediction, (tuple, list)):
        prediction = prediction[0]
    elif isinstance(prediction, dict):
        prediction = pick_present(
            prediction.get("output"),
            prediction.get("prediction"),
            prediction.get("x0"),
        )

    if prediction.device != target_batch.device:
        prediction = prediction.to(target_batch.device)
    self._require_same_shape(prediction, target_batch, "training step")

    # --- Loss: prediction vs clean target (gradient flows to generator) --
    components: dict[str, torch.Tensor] = {}
    total_loss: torch.Tensor | None = None

    env_losses = self.env.losses if self.env else {}
    if env_losses:
        for loss_name, loss_fn in env_losses.items():
            loss_val = loss_fn(prediction, target_batch)
            if isinstance(loss_val, torch.Tensor):
                components[loss_name] = loss_val
                weight = self._get_loss_weight(loss_name, epoch=epoch, iteration=iteration)
                report_weighted_terms({loss_name: (loss_val, weight)})
                if total_loss is None:
                    total_loss = weight * loss_val
                else:
                    total_loss = total_loss + weight * loss_val

    if total_loss is None:
        raise ValueError(
            "X-Diffusion found no declared loss: declare its objective in "
            "losses.image_losses (e.g. {name: l2, weight: 1.0}); the loss SSOT owns it."
        )

    self._loss_dict_reuse.clear()
    self._loss_dict_reuse.update(components)
    self._loss_dict_reuse["g_total_loss"] = total_loss

    if "loss" not in self._loss_dict_reuse:
        self._loss_dict_reuse["loss"] = total_loss

    return self._loss_dict_reuse
