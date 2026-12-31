"""Score-based diffusion generator implementing the IGenerator interface."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from spectramr.config.schemas.child_node import ChildNode
from spectramr.core.compute_device import resolve_torch_device
from spectramr.models.child_slots import ChildSlot
from spectramr.models.construction.child_builder import build_child
from spectramr.models.diffusion.score_sde.score_network import ScoreNetwork
from spectramr.models.diffusion.score_sde.sde_spec import refuse_discrete_path, resolve_sde
from spectramr.models.generators.score_based_diffusion_api import ScoreBasedDiffusionApiMixin
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model

from .cold_diffusion_support import _denoiser_capabilities
from .mixins import DiffusionMixin

logger = logging.getLogger(__name__)


@register_model(
    name="score_based_diffusion",
    training_mode="diffusion",
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
    accepts_complex=False,
    requires_paired_data=True,
)
class ScoreBasedDiffusionGenerator(ScoreBasedDiffusionApiMixin, DiffusionMixin, IGenerator, nn.Module):
    """Score-based diffusion generator using DiffusionMixin.

    Uses score-based generative modeling for high-quality image synthesis.
    Inherits shared diffusion logic from DiffusionMixin:
    - q_sample (forward diffusion)
    - p_sample (reverse diffusion step)
    - p_sample_loop (full sampling loop)
    - Schedule initialization
    """

    # The bare forward self-noises a clean input, so the Tier-2 ``input_invariant``
    # probe cannot judge measurement dependence on it. The measurement enters through
    # the strategy instead: ``training.diffusion.condition_on_input`` concatenates it
    # onto x_t at training and in the validation sampler, or a posterior sampler
    # (``sample()``, e.g. dds) takes it at inference.
    synthetic_forward_probe_skip = frozenset({"input_invariant"})

    child_slots: ClassVar[Mapping[str, ChildSlot]] = {
        "denoising_model": ChildSlot(
            defaulted=frozenset({"in_channels", "out_channels"}), swept=False
        ),
    }

    #: ``generate`` steps with the raw output as noise, so the strategy samples it instead.
    needs_pixel_chain: ClassVar[bool] = True

    #: Set by the strategy before ``sample``: the network was regressed on the clean image.
    network_predicts_x0: bool = False

    def __init__(
        self,
        denoising_model: ChildNode | Mapping[str, Any] | None = None,
        timesteps: int = 1000,
        beta_schedule: str = "linear",
        device: str | None = None,
        gradient_lambda: float = 1.0,
        entropy_lambda: float = 0.1,
        ssim_lambda: float = 0.5,
        sde_type: str | None = None,
        sigma_min: float | None = None,
        sigma_max: float | None = None,
        in_channels: int = 2,
        out_channels: int = 2,
        features: list[int] | None = None,
        num_layers: int = 2,
        inference_sampler: str | None = None,
        sampler: str | None = None,
        sampling_steps: int = 50,
        guidance_mode: str | None = None,
        guidance_scale: float | None = None,
        sigma: float | None = None,
        num_coils: int | None = None,
        cg_iters: int | None = None,
        cg_lambda: float | None = None,
        eta: float | None = None,
    ) -> None:
        """Initialize Score-Based Diffusion Generator.

        Args:
            denoising_model: ``{type, params}`` of the network that predicts noise, its channels
                defaulting to ``in_channels`` / ``out_channels``; ``None`` auto-builds a ScoreNetwork.
            timesteps: Number of diffusion timesteps.
            beta_schedule: Schedule type ('linear', 'cosine').
            device: Target device.
            gradient_lambda: Weight for gradient error loss.
            entropy_lambda: Weight for gradient entropy loss.
            ssim_lambda: Weight for SSIM loss.
            sde_type: ``None`` (discrete DDPM) or ``"vesde"`` with ``sigma_min``/``sigma_max``.
            in_channels: Channels of the data; the denoiser's default input width, and the
                ScoreNetwork input channels when ``denoising_model`` is None.
            out_channels: Channels of the target; the denoiser's default output width.
            features: ScoreNetwork per-level widths (default 32, 64, 128, 256), same condition.
            num_layers: ScoreNetwork residual blocks per level, same condition.
            inference_sampler: Posterior sampler name; ``sampler`` is the fallback, then ``ddim``.
            sampling_steps: Posterior sampler steps; the resolver injects ``training.diffusion.sampling_steps``.
            guidance_mode, guidance_scale, sigma, n_coils, cg_iters, cg_lambda, eta: Sampler
                knobs, forwarded to ``get_sampler`` only when set.
        """
        super().__init__()
        self.sde_type, self.sigma_min, self.sigma_max = resolve_sde(sde_type, sigma_min, sigma_max)

        if denoising_model is None:
            # Auto-build ScoreNetwork from kwargs; num_layers > 4 reads as total depth, so 2 per level.
            features = [32, 64, 128, 256] if features is None else features
            nf = features[0]
            ch_mult = [f // nf for f in features[1:]]
            if not ch_mult:
                ch_mult = [1, 2, 2]  # Default fallback
            num_res_blocks = num_layers
            if num_res_blocks > 4:
                num_res_blocks = 2

            self.denoising_model = ScoreNetwork(
                in_channels=in_channels,
                nf=nf,
                ch_mult=ch_mult,
                num_res_blocks=num_res_blocks,
            )
            logger.info(f"Auto-built ScoreNetwork with nf={nf}, ch_mult={ch_mult}")
        else:
            self.denoising_model = build_child(
                ScoreBasedDiffusionGenerator,
                "denoising_model",
                denoising_model,
                defaults={"in_channels": in_channels, "out_channels": out_channels},
            )

        # The accelerated-run contract picks the device: an unspecified or unavailable one raises
        # instead of landing on CPU; CPU only when the caller asks for it.
        device = resolve_torch_device(
            None if device is None else str(device),
            pipeline="train",
            source="ScoreBasedDiffusionGenerator(device=)",
        ).device
        self._device_str = device

        # Score-based specific parameters
        self.gradient_lambda = gradient_lambda
        self.entropy_lambda = entropy_lambda
        self.ssim_lambda = ssim_lambda

        # Reconstruction-inference sampler (XC.1). The score model can run a
        # CONDITIONED posterior reconstruction through the SamplerRegistry,
        # mirroring the cold-diffusion generator, so a YAML ``inference_sampler``
        # (e.g. ``dds``) is honoured end-to-end rather than silently bypassed.
        # Validated against ``SamplerRegistry`` at sample-call time via
        # ``get_sampler`` (and at config time by ``check_inference_sampler_registered``).
        self._sampler_name = str(inference_sampler or sampler or "ddim")
        self._sampling_steps = int(sampling_steps)
        # Sampler-specific knobs threaded from model_kwargs to get_sampler at
        # inference (e.g. DynamicDPS guidance_mode/guidance_scale/sigma; DDS
        # cg_iters/cg_lambda). Only forwarded if present — the sampler validates.
        self._sampler_kwargs = {
            k: v
            for k, v in (
                ("guidance_mode", guidance_mode),
                ("guidance_scale", guidance_scale),
                ("sigma", sigma),
                ("n_coils", num_coils),
                ("cg_iters", cg_iters),
                ("cg_lambda", cg_lambda),
                ("eta", eta),
            )
            if v is not None
        }

        # Initialize diffusion buffers via DiffusionMixin
        self._initialize_diffusion_buffers(timesteps, beta_schedule)

        # Move model to device
        self.to(device)

        logger.debug(
            "Initialized ScoreBasedDiffusionGenerator: timesteps=%d, schedule=%s",
            timesteps,
            beta_schedule,
        )

    @property
    def name(self) -> str:
        """Return the model name."""
        return "ScoreBasedDiffusionGenerator"

    @property
    def device(self) -> torch.device:
        """Return the device of the model."""
        return self.betas.device

    # -------------------------------------------------------------------------
    # DiffusionMixin Required Methods
    # -------------------------------------------------------------------------
    def _predict_start_from_noise(
        self,
        x_t: Tensor,
        t: Tensor,
        noise: Tensor,
    ) -> Tensor:
        """Predict x_0 from x_t and predicted noise.

        Uses DDPM formula: x_0 = (x_t - sqrt(1-α̅_t) * noise) / sqrt(α̅_t)
        """
        sqrt_one_minus_alpha_cumprod = self._extract(
            self.sqrt_one_minus_alphas_cumprod,
            t,
            x_t.shape,
        )
        sqrt_alpha_cumprod = self._extract(self.sqrt_alphas_cumprod, t, x_t.shape)

        return (x_t - sqrt_one_minus_alpha_cumprod * noise) / sqrt_alpha_cumprod

    def _model_forward(self, x: Tensor, t: Tensor, **kwargs: Any) -> Tensor:
        """Forward pass of the denoising model.

        Handles models that accept timestep (diffusion models) and
        those that don't (standard UNets).
        """
        # Decided from the signature: a TypeError raised inside the network must propagate.
        takes_time, _ = _denoiser_capabilities(self.denoising_model)
        return self.denoising_model(x, t) if takes_time else self.denoising_model(x)

    def _predict_noise(self, x: Tensor, t: Tensor) -> Tensor:
        """The noise the posterior samplers step with, whichever quantity the network was fit to."""
        output = self._model_forward(x, t)
        if not self.network_predicts_x0:
            return output
        signal = self._extract(self.sqrt_alphas_cumprod, t, x.shape)
        spread = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        return (x - signal * output) / spread

    def sample(
        self,
        measurement: Tensor,
        mask: Tensor | None = None,
        inference_timesteps: int | None = None,
        device: str | None = None,
        maps: Tensor | None = None,
        **kwargs: Any,
    ) -> Tensor:
        """Posterior reconstruction from a measurement via the SamplerRegistry (XC.1).

        Routes through ``get_sampler(self._sampler_name, model=self, ...)`` — the
        same World-A convention the cold-diffusion generator uses — so a YAML
        ``inference_sampler`` such as ``dds`` (Decomposed Diffusion Sampling) is
        consumed end-to-end. The configured sampler must be a *posterior /
        reconstruction* sampler accepting ``(measurement, mask)`` (e.g. ``dds``,
        ``dps_mri``, ``pi_gdm``); an unconditional sampler fails loud (no silent
        fallback, pitfall #9). The ``DiffusionTrainingStrategy`` multistep
        validation path invokes this when ``validation.multistep_cold_sampling``
        is set and the generator exposes ``sample``.

        Args:
            measurement: undersampled k-space ``y`` (complex, ``[B, C, H, W]``).
            mask: acquisition mask; ``None`` lets the sampler infer it.
            inference_timesteps: override the reverse-step count.
            device: target device (defaults to the measurement's device).
            maps: complex coil maps for a multi-coil measurement; the image is then one
                complex image as ``[re, im]``. A sampler that takes no maps raises.

        Returns:
            The reconstructed image.
        """
        del device, kwargs  # device follows the measurement; no extra kwargs needed.
        if self.sde_type is not None:
            refuse_discrete_path(self, f"the {self._sampler_name!r} posterior sampler")
        from spectramr.models.diffusion.samplers import get_sampler

        steps = int(inference_timesteps or self._sampling_steps)
        self.eval()
        with torch.no_grad():
            sampler = get_sampler(
                self._sampler_name,
                model=self,
                num_timesteps=self.timesteps,
                sampling_steps=steps,
                **self._sampler_kwargs,
            )
            if maps is None:
                return sampler.sample(measurement, mask)
            return sampler.sample(measurement, mask, maps=maps)
