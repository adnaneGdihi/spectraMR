"""VAEVQVAE Training Strategy Module

This module contains VAE and VQVAE training strategies.
"""

import logging
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.module_utils import unwrap_model
from spectramr.infrastructure.training.contexts import TrainingEnvironment
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.precision_annotations import (
    VAEPrecisionManager,
    VQVAEPrecisionManager,
)
from spectramr.infrastructure.training.step_io import accepts_step_io
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    validation_prepared_input,
)
from spectramr.infrastructure.training.strategies.validation_rng import fixed_validation_draws
from spectramr.infrastructure.training.utils.metric_windows import LatentKLWindow
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.computers import (
    UnifiedVAELossComputer,
    UnifiedVQVAELossComputer,
)
from spectramr.models.losses.latent_orthogonality_loss import (
    LatentOrthogonalityLoss,
    latent_cross_covariance,
)

from .base import BaseTrainingStrategy

logger = logging.getLogger(__name__)


class VAETrainingStrategy(BaseTrainingStrategy):
    """Variational Autoencoder (VAE) training strategy.

    Implements probabilistic latent variable model with encoder-decoder architecture.
    Combines reconstruction loss with KL divergence regularization for learned
    posterior distribution.

    ## VAE Objective

    The VAE loss combines two complementary objectives:

    1. **Reconstruction Loss**: Negative log-likelihood of decoding
       - Measures reconstruction quality (L1/L2 with target)
       - Encourages latent code informativeness

    2. **KL Regularization**: Divergence from prior distribution
       - Prevents posterior collapse via KL divergence
       - Encourages meaningful latent structure

    Total Loss = Reconstruction + β·KL(q||p)  where β is weighting factor

    ## Configuration Parameters

    - `training.training_mode`: Must be 'vae'
    - `training.vae.latent_dim`: Latent space dimensions (e.g., 128)
    - `training.vae.kl_weight`: KL divergence weight (β scheduling)
    - `model.model_type`: VAE architecture (e.g., 'standard_vae')

    ## Encoding Process

    1. Input image → Encoder → Mean (μ) & Logvariance (σ²)
    2. Sample latent z ~ N(μ, σ²) using reparameterization trick
    3. Latent z → Decoder → Reconstructed image

    ## Loss Components

    - **Reconstruction Loss**: L1 or L2 between prediction and target (configurable)
    - **KL Divergence**: -0.5·Σ[1 + logvar - mu² - exp(logvar)]
    - **Perceptual Loss**: Optional VGG-based feature matching (if configured)
    - **Adversarial Loss**: Optional GAN discriminator (if configured)

    ## Validation & Generation

    - **Validation**: PSNR/SSIM on reconstructed images via compute_metrics()
    - **Generation**: Sample from prior N(0,I) and decode
    - **Interpolation**: Smooth transitions in latent space

    ## Phase 4b-1 Enhancement

    Enhanced with explicit precision annotations to prevent silent casting errors
    and ensure numerically stable KL divergence computation. VAEPrecisionManager
    ensures KL computed in FP32 even when AMP enabled.

    Attributes:
        state: TrainingState with VAE model
        loss_computer: UnifiedVAELossComputer for multi-term loss aggregation
        precision_manager: VAEPrecisionManager for numerical stability
        device: Torch device for computation
    """

    capabilities = StrategyCapabilities(paradigm="vae", lifecycle_stage=LifecycleStage.OBJECTIVE)

    inference_family: ClassVar[str | None] = "vae"

    #: The step dict carries the computer's components verbatim, stamped count included.
    forwards_loss_components: ClassVar[bool] = True

    #: The structural terms ``UnifiedVAELossComputer`` stacks without a loss-list entry.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"reconstruction", "kl"})

    _kl_window: LatentKLWindow | None = None
    _kl_window_skip_noted: bool = False

    def __init__(
        self,
        env: TrainingEnvironment | None = None,
        device: torch.device | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(env=env, device=device, **kwargs)

        # Explicitly access env/config for execution graph validation
        self._env = self.env
        self._config = self.config

        # Initialize strategy-specific components using unified loss computer
        self.loss_computer = UnifiedVAELossComputer(
            config=self.config, device=self.device, losses=self.env.losses
        )

        # Phase 4b-1: Initialize precision manager for explicit tracking
        self.precision_manager = VAEPrecisionManager(device=self.device)

        self._kl_window = LatentKLWindow(self.device)
        self._metric_windows = (self._kl_window,)

        self._setup_strategy_specific_components()
        self._refuse_inconsistent_latent_knobs()

    def _setup_strategy_specific_components(self) -> None:
        """Initialize VAE-specific components and perform validation."""
        self._verify_strategy_config()
        self._log_config_features(self.logging_service)

    def _orthogonality_loss(self) -> LatentOrthogonalityLoss | None:
        """The declared ``latent_orthogonality`` term, if the arm has one."""
        losses = getattr(self.env, "losses", None) if self.env else None
        if not isinstance(losses, dict):
            return None
        found = [fn for fn in losses.values() if isinstance(fn, LatentOrthogonalityLoss)]
        return found[0] if found else None

    def _refuse_inconsistent_latent_knobs(self) -> None:
        """A deterministic VAE needs a zero KL weight; the orthogonality term a batch of >= 2."""
        gen = getattr(self.env, "generator", None) if self.env else None
        model = getattr(gen, "module", gen)
        if getattr(model, "deterministic", False) is True:
            final_kl = self.loss_computer._get_loss_weight("kl", 0, iteration=2**31)
            if final_kl > 0:
                raise ValueError(
                    f"model_kwargs.deterministic: true decodes z = mu, so the KL term (final "
                    f"weight {final_kl}) only shrinks mu; set training.vae.kl_anneal_end: 0.0 "
                    "and enable_kl_annealing: false for the deterministic-AE comparator."
                )
        if self._orthogonality_loss() is not None:
            batch = int(self.config.data.loader.batch_size)
            if batch < 2:
                raise ValueError(
                    f"latent_orthogonality is a batch cross-covariance and data.loader."
                    f"batch_size={batch} gives it no second sample; use >= 2."
                )

    def declared_metric_keys(self) -> frozenset[str]:
        """Declare ``structural_prior`` when the generator stamps it (see ``_compute_losses_impl``)."""
        keys = set(super().declared_metric_keys())
        gen = getattr(getattr(self, "env", None), "generator", None)
        if gen is not None and callable(
            getattr(type(unwrap_model(gen)), "structural_prior_loss", None)
        ):
            keys.add("structural_prior")
        return frozenset(keys)

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute losses for VAE training step with AMP support.

        Phase 4b-1: Enhanced with explicit precision annotations.
        Ensures KL divergence maintained in FP32 for numerical stability
        via VAEPrecisionManager.

        Args:
            input_batch: Low-resolution input tensor batch.
            target_batch: High-resolution target tensor batch.
            epoch: Current epoch index.
            **kwargs: Additional optional context.

        Returns:
            Dictionary of loss tensors.
        """
        # Forward pass through VAE model (encoder may use AMP)
        # Output precision depends on autocast context (FP16 if AMP enabled)
        output = self.env.generator(input_batch)

        # Handle different model output formats
        if isinstance(output, tuple) and len(output) >= 3:
            # True VAE model returning (reconstruction, mu, logvar, [z])
            hr_fakes, mu, logvar = output[0], output[1], output[2]
            z_eval = output[3] if len(output) > 3 else None
            has_posterior = True
        elif isinstance(output, dict):
            # Dict output format
            hr_fakes = output.get("reconstruction", output.get("output", input_batch))
            mu = output.get("mu", torch.zeros(input_batch.shape[0], 1, device=input_batch.device))
            logvar = output.get(
                "logvar",
                torch.zeros(input_batch.shape[0], 1, device=input_batch.device),
            )
            z_eval = output.get("z", None)
            has_posterior = "mu" in output and "logvar" in output
        else:
            hr_fakes = output
            # A model may return a BARE TENSOR and still be a real VAE, caching its
            # posterior for retrieval instead of widening the forward signature —
            # `slat_vae_slab_to_volume` does exactly this (`last_aux()` returns the
            # cached mu/logvar; its `forward` only emits them under an opt-in
            # `return_structured=True` that nothing on this path passes).
            #
            # Falling straight through to dummy zeros made KL identically 0 for those
            # arms: the beta schedule was routed correctly and then multiplied a
            # constant zero, so the "VAE" trained as a plain autoencoder with an
            # unregularised latent (a silent-fallback facade, pitfalls #9/#16). Ask
            # the model for its posterior before assuming it has none.
            # Read through unwrap_model: DDP/DP hide attributes, and last_aux() was
            # set by the wrapper's forward on the inner module.
            last_aux = getattr(unwrap_model(self.env.generator), "last_aux", None)
            aux = last_aux() if callable(last_aux) else None

            if (
                isinstance(aux, dict)
                and aux.get("mu") is not None
                and aux.get("logvar") is not None
            ):
                mu, logvar = aux["mu"], aux["logvar"]
                z_eval = aux.get("z")
                has_posterior = True
            else:
                # Genuinely not a VAE (e.g. a plain UNet) — reconstruction-only, with
                # a zero KL contribution.
                mu = torch.zeros(input_batch.shape[0], 1, device=input_batch.device)
                logvar = torch.zeros(input_batch.shape[0], 1, device=input_batch.device)
                z_eval = None
                has_posterior = False

        # Phase 4b-1: Use precision manager to ensure KL numerical stability
        # Casts to FP32 for KL computation only (avoids 2-5% convergence loss)
        mu_fp32, logvar_fp32 = self.precision_manager.prepare_latent_for_kl_computation(mu, logvar)

        # Reconstruction loss can stay in FP16 (less numerically sensitive)
        reconstruction_input = hr_fakes

        # Autoencoder semantics: an autoencoder arm MUST supply target ≡ input
        # (data.bidirectional_mode: hf_to_hf / ulf_to_ulf drops the opposite
        # arm so the self-supervised branch aliases target=input). Raise on a
        # missing / empty / shape-mismatched target instead of silently
        # substituting input_batch — that former fallback (pitfall #9) MASKED a
        # hf_to_ulf translation config as an autoencoder and corrupted the
        # frozen stage-2 latent (2026-07 ldm_two_stage_ulf_to_hf triage).
        if (
            target_batch is None
            or target_batch.numel() == 0
            or target_batch.shape != reconstruction_input.shape
        ):
            raise ValueError(
                "VAE reconstruction target is missing or shape-mismatched "
                f"(target={None if target_batch is None else tuple(target_batch.shape)}, "
                f"pred={tuple(reconstruction_input.shape)}). An autoencoder arm must "
                "supply target ≡ input: set data.bidirectional_mode: hf_to_hf / "
                "ulf_to_ulf, or use training_mode: reconstruction for a translator."
            )

        # [FIX] Use UnifiedVAELossComputer with losses_dict
        env_losses = getattr(self.env, "losses", None) or {}

        # Thread the live ``iteration`` so the computer's KL-anneal schedule
        # (beta ramps from kl_beta_start to kl_beta_end over kl_anneal_steps)
        # actually advances. Dropping it froze beta at beta_start (default 0)
        # for the whole run — an unregularised autoencoder masquerading as a
        # VAE (CLAUDE.md pitfall #16/#20).
        iteration = int(kwargs.get("iteration", 0) or 0)
        loss_output = self.loss_computer.compute(
            pred=reconstruction_input,
            target=target_batch,
            epoch=epoch,
            iteration=iteration,
            posterior=(mu_fp32, logvar_fp32),
            z=z_eval,
            discriminator=kwargs.get("discriminator"),
            losses_dict=env_losses,
        )

        total_loss = loss_output.total
        components = loss_output.components

        # A bare-tensor VAE may declare its own structural prior; slat_vae_slab_to_volume's
        # occupancy/sparsity weights reach the objective only through this hook (#642).
        inner_gen = unwrap_model(self.env.generator)
        if not isinstance(output, (tuple, dict)) and callable(
            getattr(type(inner_gen), "structural_prior_loss", None)
        ):
            structural = inner_gen.structural_prior_loss(target_batch)
            total_loss = total_loss + structural
            components = {**components, "structural_prior": structural}

        # One KL weight owner: the computer's annealed beta x declared kl weight, also for kl_override.
        kl_weight = self.loss_computer._get_loss_weight("kl", epoch, iteration=iteration)

        kl_term = components.get("kl")
        if kl_term is None:
            kl_term = torch.zeros((), device=total_loss.device)

        # Build losses dict
        self._loss_dict_reuse.clear()
        self._loss_dict_reuse.update(components)
        self._loss_dict_reuse.update(
            {
                "g_total_loss": total_loss,
                # UnifiedVAELossComputer stores the term as "kl" (#642).
                "g_loss_kl": kl_term,
                "kl_weight": kl_weight,
            }
        )

        # Phase 3 (2026-05-22): models with a non-Gaussian or aggregated
        # latent (ladder VAE, hyperspherical/vMF VAE, MoE-VAE) cannot express
        # their KL through a single Gaussian (mu, logvar) pair, so they emit a
        # ``kl_override`` (their exact KL) and optional ``aux_loss`` in the
        # output dict. We add these to the total here. The branch is additive
        # and only fires when the keys are present, so all existing Gaussian
        # VAE models are unaffected.
        if isinstance(output, dict):
            kl_override = output.get("kl_override")
            if kl_override is not None:
                total_loss = total_loss + kl_weight * kl_override
                self._loss_dict_reuse["g_loss_kl"] = kl_override
            aux_loss = output.get("aux_loss")
            if aux_loss is not None:
                total_loss = total_loss + aux_loss
                self._loss_dict_reuse["loss_aux"] = aux_loss
            self._loss_dict_reuse["g_total_loss"] = total_loss

        # Placeholder zeros and a non-Gaussian kl_override are not a posterior to rank.
        kl_overridden = isinstance(output, dict) and output.get("kl_override") is not None
        training = torch.is_grad_enabled() and unwrap_model(self.env.generator).training
        record_kl = has_posterior and not kl_overridden and training
        if self._kl_window is not None and record_kl:
            self._kl_window.update(mu_fp32, logvar_fp32)
        elif self._kl_window is not None and training and not self._kl_window_skip_noted:
            self._kl_window_skip_noted = True
            logger.info(
                "[VAE] kl_latent_* CSV columns stay empty: %s.",
                "the model's KL is a kl_override" if kl_overridden else "no Gaussian posterior",
            )

        if "loss" not in self._loss_dict_reuse:
            self._loss_dict_reuse["loss"] = total_loss

        # [ENHANCEMENT] Compute training metrics (PSNR, SSIM, MAE) for monitoring.
        # Use the live loop ``iteration`` (resolved above) — ``self.env.step`` is
        # frozen at 0, which would defeat the train_metric_interval throttle and
        # recompute SSIM/PSNR/MAE every step (pitfall #16).
        train_metrics = self._compute_training_metrics(
            pred=hr_fakes,
            target=target_batch,
            config=self.config,
            current_step=iteration,
        )

        # Phase 5: Ensure strict type compliance (dict[str, Tensor])
        for k, v in train_metrics.items():
            if not isinstance(v, torch.Tensor):
                self._loss_dict_reuse[k] = torch.tensor(v, device=hr_fakes.device)
            else:
                self._loss_dict_reuse[k] = v

        return self._loss_dict_reuse

    @accepts_step_io
    def validation_step(
        self,
        batch: Any,
        input_batch: torch.Tensor | None = None,
        target_batch: torch.Tensor | None = None,
        epoch: int = 0,
        **kwargs: Any,
    ) -> dict[str, float]:
        # Use absolute import to avoid resolution errors

        if input_batch is None or target_batch is None:
            input_batch, target_batch = self._unpack_batch(batch)
        input_batch = validation_prepared_input(self, input_batch)
        # The declared chains, as base.train_step applies them before the loss.
        input_batch, target_batch = self._validation_chained_pair(input_batch, target_batch)

        with torch.no_grad():
            # The reparameterisation draw is pinned per batch, so repeated passes agree.
            with fixed_validation_draws(input_batch.device, kwargs.get("batch_idx", 0)):
                vae_output = self.env.generator(input_batch)

            # Handle different output formats
            if isinstance(vae_output, tuple) and len(vae_output) >= 3:
                # VAE returns tuple: (reconstruction, mu, logvar)
                hr_fakes, mu, logvar = vae_output[0], vae_output[1], vae_output[2]
            elif isinstance(vae_output, dict):
                # Handle dict output for compatibility
                hr_fakes = vae_output.get("reconstruction", vae_output.get("output", input_batch))
                mu = vae_output.get(
                    "mu",
                    torch.zeros(input_batch.shape[0], 1, device=input_batch.device),
                )
                logvar = vae_output.get(
                    "logvar",
                    torch.zeros(input_batch.shape[0], 1, device=input_batch.device),
                )
            else:
                # A bare tensor may still carry a cached posterior, as on the training path.
                hr_fakes = vae_output
                last_aux = getattr(unwrap_model(self.env.generator), "last_aux", None)
                aux = last_aux() if callable(last_aux) else None
                if (
                    isinstance(aux, dict)
                    and aux.get("mu") is not None
                    and aux.get("logvar") is not None
                ):
                    mu, logvar = aux["mu"], aux["logvar"]
                else:
                    mu = torch.zeros(input_batch.shape[0], 1, device=input_batch.device)
                    logvar = torch.zeros(input_batch.shape[0], 1, device=input_batch.device)

            # Autoencoder semantics: target ≡ input is guaranteed by the data
            # layer (bidirectional_mode: hf_to_hf / ulf_to_ulf). Raise on a
            # missing / mismatched target rather than silently substituting
            # input — the removed fallback masked a translation config as an
            # autoencoder (pitfall #9); see ``_compute_losses_impl`` above.
            if (
                target_batch is None
                or target_batch.numel() == 0
                or target_batch.shape != hr_fakes.shape
            ):
                raise ValueError(
                    "VAE validation target is missing or shape-mismatched "
                    f"(target={None if target_batch is None else tuple(target_batch.shape)}, "
                    f"pred={tuple(hr_fakes.shape)}). An autoencoder arm must supply "
                    "target ≡ input: set data.bidirectional_mode: hf_to_hf / "
                    "ulf_to_ulf, or use training_mode: reconstruction."
                )

            # Ensure tensors are on the same device
            if hr_fakes.device != target_batch.device:
                hr_fakes = hr_fakes.to(target_batch.device)

            # Standardized Metric Computation
            val_config = getattr(self.config, "validation", None)
            compute_img_metrics = val_config.scoring.enable_image_metrics if val_config else True

            metrics = {}
            if compute_img_metrics:
                # [Refactor] Use SSOT ValidationMetricsComputer
                computer = self._get_validation_metrics_computer(self.config)
                computed = computer.compute(hr_fakes, target_batch)

                # Apply prefix
                for k, v in computed.items():
                    metrics[f"val_{k}"] = v

            # Add VAE-specific metrics (only if mu/logvar are meaningful)
            if mu.numel() > 0:
                kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
                metrics["kl_divergence"] = kl_loss
                metrics["latent_std"] = torch.exp(0.5 * logvar).mean()
            ortho = self._orthogonality_loss()
            # A batch of 1 has no cross-covariance; that batch reports none.
            if ortho is not None and mu.dim() == 2 and mu.shape[0] >= 2:
                metrics["latent_orthogonality"] = latent_cross_covariance(mu.float(), ortho.split)

            return self._convert_metrics_to_floats(metrics)

    # NOTE: the former ``_get_kl_weight`` annealing helper was removed (audit
    # 2026-06). It had zero callers and was the sole reader of
    # ``anneal_kl_beta``/``kl_beta_start``/``kl_anneal_steps``; the live KL path
    # is ``UnifiedVAELossComputer._get_loss_weight("kl", ..., iteration)``, which
    # now performs the start→end linear annealing those knobs describe.


class VQVAETrainingStrategy(BaseTrainingStrategy):
    """Vector Quantized Variational Autoencoder (VQ-VAE) training strategy.

    Combines discrete latent codes with continuous features for stable,
    high-quality image reconstruction. Avoids posterior collapse via quantization
    constraint instead of KL regularization.

    ## VQ-VAE Architecture

    1. **Encoder**: Image → Continuous latent embedding z_e ∈ ℝ^(H×W×D)
    2. **Vector Quantizer**: Discrete codebook with nearest-neighbor lookup
       - Maps z_e to nearest codebook vector z_q via L2 distance
       - Maintains pool of K diverse code vectors (codebook)
       - Implements straight-through gradient estimator
    3. **Decoder**: Quantized codes z_q → Reconstructed image

    ## Key Advantages Over Standard VAE

    - ✅ Avoids posterior collapse (discrete codes prevent KL→0)
    - ✅ Stable training (no KL annealing scheduling needed)
    - ✅ Better reconstruction quality (fewer samples wasted on variance)
    - ✅ Codes amenable to further generation (e.g., autoregressive prior)
    - ✅ Interpretable code usage (discrete codebook analysis)

    ## Loss Components

    1. **Reconstruction Loss**: MSE/L1 between input and decoder output
       - Main training signal (primary loss)
       - Encourages accurate reconstructions

    2. **Codebook Loss** (commitment): Weight codes toward encoder outputs
       - β·||sg[z_e] - z_q||²  where sg[] = stop-gradient
       - Prevents codebook drift relative to encoder evolution

    3. **Dictionary Loss**: Update codebook toward encoder outputs
       - γ·||z_e - sg[z_q]||²
       - Ensures codebook stays current with changing encoder

    Total Loss = MSE(x, Dec(Q(Enc(x)))) + β·||sg[z_e] - z_q||² + γ·||z_e - sg[z_q]||²

    where Q = quantization operation, z_e = encoder latent, z_q = quantized vector

    ## Training Configuration

    - `training.training_mode`: 'vqvae' or 'reconstruction'
    - `training.vae.latent_dim`: Dimensionality of code vectors (e.g., 4)
    - `training.vae.num_codes`: Size of codebook (e.g., 512, 1024)
    - `training.vae.commitment_cost`: β weighting for codebook loss (default 0.25)
    - `training.vae.commitment_weight`: γ weighting for dictionary loss
    - `model.model_type`: VQ-VAE architecture (e.g., 'vqvae_unet')

    ## Code Pruning & Diversity Monitoring

    Tracks key metrics to identify under-utilized or collapsed codes:
    - **Perplexity**: Effective number of codes used (target: high, e.g., >0.95*K)
    - **Usage**: Count of unique codes assigned per batch (histogram)
    - **Entropy**: Shannon entropy of code distribution (0=collapsed, 1=uniform)
    - **Dead Codes**: Zero-usage codes flagged for potential reset

    ## Inference

    1. **Encoding**: Image → Encoder → z_e {nearest codebook lookup} → z_q
    2. **Decoding**: z_q → Decoder → Reconstructed image
    3. **Generation**: Sample codes from learned prior (if trained) → Decode
    4. **Interpolation**: Linear interpolation in quantized code space

    ## Phase 4b-1 Enhancement

    Enhanced with explicit precision annotations to prevent silent casting errors
    and ensure numerically stable VQ loss computation. VQVAEPrecisionManager tracks
    vector quantization loss in FP32 for gradient stability.

    Attributes:
        state: TrainingState with VQ-VAE model
        loss_computer: UnifiedVQVAELossComputer for multi-term loss aggregation
        precision_manager: VQVAEPrecisionManager for numerical stability
        codebook: Discrete quantization codebook vectors
        num_codes: Size of codebook (e.g., 512)
        latent_dim: Dimensionality of each code vector
        device: Device for computation (CUDA/CPU)
        perplexity: Current codebook usage perplexity metric
    """

    capabilities = StrategyCapabilities(paradigm="vqvae", lifecycle_stage=LifecycleStage.OBJECTIVE)

    inference_family: ClassVar[str | None] = "vqvae"

    #: The step dict carries the computer's components verbatim, stamped count included.
    forwards_loss_components: ClassVar[bool] = True

    #: The structural terms ``UnifiedVQVAELossComputer`` stacks without a loss-list entry.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"reconstruction", "vq_loss"})

    def __init__(
        self,
        env: TrainingEnvironment | None = None,
        device: torch.device | None = None,
        **kwargs: object,
    ) -> None:
        super().__init__(env=env, device=device, **kwargs)

        # Explicitly access env/config for execution graph validation
        self._env = self.env
        self._config = self.config

        # Initialize strategy-specific components using unified loss computer
        self.loss_computer = UnifiedVQVAELossComputer(config=self.config, device=self.device)

        # Phase 4b-1: Initialize precision manager for VQ loss tracking
        self.precision_manager = VQVAEPrecisionManager(device=self.device)

        self._setup_strategy_specific_components()

    def _setup_strategy_specific_components(self) -> None:
        """Initialize VQ-VAE-specific components and perform validation."""
        self._verify_strategy_config()
        self._log_config_features(self.logging_service)

    def _compute_losses_impl(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        epoch: int,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """
        Compute losses for VQ-VAE training step with AMP support.

        Phase 4b-1: Enhanced with explicit precision annotations.
        Vector quantization loss maintained in FP32 for gradient stability
        via VQVAEPrecisionManager.

        Args:
            input_batch: Low-resolution input tensor batch.
            target_batch: High-resolution target tensor batch.
            epoch: Current epoch index.
            **kwargs: Additional optional context.

        Returns:
            Dictionary of loss tensors.
        """
        # Forward pass - use generator, falling back to model if needed
        model = getattr(self.state, "generator", None) or getattr(self.state, "model", None)
        if model is None:
            raise AttributeError("Neither state.generator nor state.model is available")
        outputs = model(input_batch)

        # Handle different output formats
        if isinstance(outputs, dict):
            reconstruction = outputs.get("reconstruction", outputs.get("output", input_batch))
            vq_loss = outputs.get("vq_loss")
            perplexity = outputs.get("perplexity")
        elif isinstance(outputs, tuple) and len(outputs) >= 2:
            reconstruction = outputs[0]
            vq_loss = outputs[1] if len(outputs) > 1 else None
            perplexity = outputs[2] if len(outputs) > 2 else None
        else:
            # Standard tensor output - just reconstruction
            reconstruction = outputs
            vq_loss = None
            perplexity = None

        # Get VQ-specific losses from model if available
        # Phase 4b-1: Use precision manager to ensure VQ loss stability
        if vq_loss is not None:
            vq_loss = self.precision_manager.validate_vq_loss_precision(vq_loss)

        if perplexity is not None and perplexity.dtype != torch.float32:
            perplexity = perplexity.float()

        # [FIX] Use UnifiedVQVAELossComputer with losses_dict
        env_losses = getattr(self.env, "losses", None) or {}

        # Live loop iteration (loop_state seam): frozen at 0, every warm-up-gated term
        # (``l1`` included) weighs 0.0 for the whole run.
        iteration = resolve_loop_iteration(self)
        loss_output = self.loss_computer.compute(
            pred=reconstruction,
            target=target_batch,
            epoch=epoch,
            iteration=iteration,
            vq_loss=vq_loss,
            perplexity=perplexity,
            losses_dict=env_losses,
        )

        total_loss = loss_output.total
        components = loss_output.components

        # Build losses dict
        self._loss_dict_reuse.clear()
        self._loss_dict_reuse.update(components)
        self._loss_dict_reuse["g_total_loss"] = total_loss

        if "loss" not in self._loss_dict_reuse:
            self._loss_dict_reuse["loss"] = total_loss

        # [ENHANCEMENT] Compute training metrics (PSNR, SSIM, MAE) for monitoring.
        train_metrics = self._compute_training_metrics(
            pred=reconstruction,
            target=target_batch,
            config=self.config,
            current_step=iteration,
        )

        # Phase 5: Ensure strict type compliance (dict[str, Tensor])
        for k, v in train_metrics.items():
            if not isinstance(v, torch.Tensor):
                self._loss_dict_reuse[k] = torch.tensor(v, device=reconstruction.device)
            else:
                self._loss_dict_reuse[k] = v

        return self._loss_dict_reuse

    @accepts_step_io
    def validation_step(
        self,
        batch: Any,
        input_batch: torch.Tensor | None = None,
        target_batch: torch.Tensor | None = None,
        epoch: int = 0,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validation step for VQ-VAE.

        Args:
            batch: Input batch.
            input_batch: Low-resolution input tensor.
            target_batch: High-resolution target tensor.
            epoch: Current epoch.
            **kwargs: Additional arguments.

        Returns:
            Dictionary of validation metrics.
        """
        if input_batch is None or target_batch is None:
            input_batch, target_batch = self._unpack_batch(batch)
        input_batch = validation_prepared_input(self, input_batch)
        # The declared chains, as base.train_step applies them before the loss.
        input_batch, target_batch = self._validation_chained_pair(input_batch, target_batch)
        # Use absolute import to avoid resolution errors

        with torch.no_grad():
            # VQ-VAE validation uses reconstruction error
            vqvae_output = self.env.generator(input_batch)

            # Handle different output formats
            if isinstance(vqvae_output, tuple) and len(vqvae_output) >= 2:
                # VQ-VAE returns tuple: (reconstruction, vq_loss, ...)
                hr_fakes = vqvae_output[0]
                vq_loss = vqvae_output[1]
            elif isinstance(vqvae_output, dict):
                # Handle dict output
                hr_fakes = vqvae_output.get(
                    "reconstruction", vqvae_output.get("output", input_batch)
                )
                vq_loss = vqvae_output.get("vq_loss")
                if vq_loss is None:
                    vq_loss = torch.zeros((), device=hr_fakes.device)
            else:
                # Non-VQVAE model (e.g., UNet) - just use reconstruction
                hr_fakes = vqvae_output
                vq_loss = torch.zeros((), device=vqvae_output.device)

            # Ensure tensors are on the same device
            if hr_fakes.device != target_batch.device:
                hr_fakes = hr_fakes.to(target_batch.device)

            # Standardized Metric Computation
            val_config = self.config.validation if hasattr(self.config, "validation") else None
            compute_img_metrics = val_config.scoring.enable_image_metrics if val_config else True

            metrics = {}
            if compute_img_metrics:
                # [Refactor] Use SSOT ValidationMetricsComputer
                computer = self._get_validation_metrics_computer(self.config)
                computed = computer.compute(hr_fakes, target_batch)

                # Apply prefix
                for k, v in computed.items():
                    metrics[f"val_{k}"] = v

            # Add VQ-VAE specific metrics
            if vq_loss is not None:
                # Use detach() to keep as tensor for deferred logging
                if isinstance(vq_loss, torch.Tensor):
                    metrics["vq_loss"] = vq_loss.detach()
                else:
                    metrics["vq_loss"] = vq_loss

            return self._convert_metrics_to_floats(metrics)
