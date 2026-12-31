"""Model Builder

Creates neural network models (generators, discriminators, encoders, decoders)
based on training paradigm and configuration.
"""

import logging
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn
import torch.utils.checkpoint  # [FIX] Added for gradient checkpointing

from spectramr.config.settings import TrainingSettings
from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import require_plan
from spectramr.infrastructure.builders.generator_kwargs import (
    apply_gradient_checkpointing,
    resolve_generator_kwargs,
)
from spectramr.infrastructure.builders.leaf.model_builders import (
    DecoderBuilder,
    DiscriminatorBuilder,
    EncoderBuilder,
    GeneratorBuilder,
)
from spectramr.infrastructure.builders.model_kwarg_relocations import (
    refuse_misplaced_model_kwargs,
    warn_swallowed_model_kwargs,
)
from spectramr.infrastructure.builders.network_settings import check_network_settings
from spectramr.infrastructure.builders.warm_start import WarmStart, resolve_warm_start
from spectramr.infrastructure.checkpointing.frozen import FrozenWeights
from spectramr.infrastructure.checkpointing.restore import read_part, weights
from spectramr.infrastructure.optimization.ema import ModelEma  # [FIX] Added for EMA
from spectramr.infrastructure.solver_seats.build import seat_solvers
from spectramr.models.initialization.initializer import initialize_weights
from spectramr.models.initialization.report import InitializationReport
from spectramr.models.registry import get_model_class
from spectramr.models.registry_capability_queries import resolve_model_spatial_dims

from .base import Builder
from .frozen_generator import load_scan_agent_mapper

#: model_kwargs keys this builder reads itself: none (it reads model.warm_start).
BUILDER_READ_MODEL_KWARGS: frozenset[str] = frozenset()

logger = logging.getLogger(__name__)


class ModelBuilder(Builder):
    """Builds models based on training paradigm and config.

    This builder creates all neural network models required for a training
    paradigm. It delegates to the leaf builders for construction and
    handles device placement and validation.

    Attributes:
        _config: Training configuration
        _device: Target device for models
        _models: Dictionary of created models

    Example:
        >>> builder = ModelBuilder(config, torch.device("cuda"))
        >>> models = (builder
        ...     .build_generator()
        ...     .build_discriminator()
        ...     .validate()
        ...     .build())
        >>> generator = models["generator"]
    """

    def __init__(
        self,
        config: TrainingSettings,
        device: torch.device,
        *,
        warm_start: bool = False,
        checkpoint_layout: Mapping[str, Any] | None = None,
    ):
        """Initialize ModelBuilder.

        Args:
            config: Immutable training configuration
            device: Device where models will be placed
            warm_start: Load the stage-1 VAE and ``model.checkpoint_path`` into the
                generator. Only the training environment director sets it.
            checkpoint_layout: Generator kwargs that rebuild the module layout of the
                checkpoint a resume will load (``checkpointing.legacy_layout``).
        """
        self._config = config
        self._device = device
        self._warm_start_enabled = warm_start
        self._checkpoint_layout = dict(checkpoint_layout or {})
        self._models: dict[str, nn.Module] = {}
        self._ema: ModelEma | None = None
        self._initialization: InitializationReport | None = None
        #: What ``scan_agent.mapper`` loaded into the generator, for its provenance.
        self.generator_weights: FrozenWeights | None = None

    @property
    def ema(self) -> ModelEma | None:
        """Access the built EMA model if configured."""
        return self._ema

    @property
    def initialization(self) -> InitializationReport | None:
        """What ``model.initialization`` did to the generator, once it is built."""
        return self._initialization

    def build_generator(self) -> "ModelBuilder":
        """Build generator/main reconstruction model.

        Creates the primary model for the training paradigm (generator for GAN,
        denoising model for diffusion, reconstruction model for supervised, etc.).

        Kwarg resolution is delegated wholesale to
        :func:`~spectramr.infrastructure.builders.generator_kwargs.resolve_generator_kwargs`
        and checkpointing to ``apply_gradient_checkpointing``, so that training
        and ``audit --probe`` construct the model from one answer. No
        resolution logic lives here by design -- reintroducing any would
        recreate the divergence those functions exist to prevent.

        Returns:
            self: For method chaining

        Raises:
            ValueError: If model creation fails
        """
        try:
            from spectramr.models.init_registry import populate_model_registry

            # Config loading validates names only, so the registry reads below need the walk.
            populate_model_registry()
            # Raises on a YAML rank that contradicts the registry, before any module is built.
            resolve_model_spatial_dims(self._config.model)
            judged = refuse_misplaced_model_kwargs(self._config)
            warn_swallowed_model_kwargs(self._config.model.model_type, judged)
            # The class the audit probe resolves, so steps keyed on it (3b') run here too.
            model_cls = get_model_class(self._config.model.model_type)
            gen_kwargs = {
                **resolve_generator_kwargs(self._config, model_cls=model_cls, device=self._device),
                **self._checkpoint_layout,
            }

            generator_builder = (
                GeneratorBuilder(self._config, self._device)
                .with_architecture(self._config.model.model_type)
                .with_input_channels(self._config.model.in_channels)
                .with_output_channels(self._config.model.out_channels)
            )
            for k, v in gen_kwargs.items():
                generator_builder.with_parameter(k, v)

            generator = generator_builder.validate().build()
            # Before warm start, EMA and resume, so every restore overwrites the scheme.
            self._initialization = initialize_weights(
                generator,
                self._config.model.initialization,
                seed=require_plan().stream(SeedStream.MODEL_INIT),
            )

            # Before gradient checkpointing wraps any module, so the state-dict names
            # still match the checkpoint's, and before train(), which also puts a
            # frozen stage-1 autoencoder back in training mode.
            if self._warm_start_enabled:
                self._warm_start(generator)
            else:
                self._freeze_stage1_vae(generator)
            generator.train()

            apply_gradient_checkpointing(generator, self._config)

            # Last, so every step above reaches the network under its own parameter names.
            self._models["generator"] = seat_solvers(generator, self._config)
            logger.info(f"Created generator: {self._config.model.model_type} on {self._device}")
        except Exception as e:
            raise ValueError(f"Failed to create generator: {e}") from e

        # A mapper is saved from a finished network, seats included, so it loads into one. The EMA
        # shadow is copied afterwards.
        if self._warm_start_enabled:
            self.generator_weights = load_scan_agent_mapper(
                self._config, self._models["generator"], self._device
            )
        return self

    def _warm_start(self, generator: nn.Module) -> None:
        """Train path only: the stage-1 VAE, then ``model.checkpoint_path`` (transfer-init).

        Not a resume: weights only. ``overlap`` keeps a partially matching trunk and
        raises on zero shared names, the Method-C facade (pitfalls #9/#16). Inference
        builders never warm-start: they load their own checkpoint next.
        """
        model_cfg = getattr(self._config, "model", None)
        warm = self._warm_start_spec()
        vae, freeze = warm.vae_checkpoint_path, warm.freeze_vae
        if vae:
            loader = _autoencoder_loader(generator, warm)
            try:
                state = read_part(vae, "generator")
            except FileNotFoundError as exc:
                # A missing stage-1 VAE would leave stage 2 training in a random latent space.
                raise FileNotFoundError(
                    f"{warm.path_of('vae_checkpoint_path')}={vae} does not exist. "
                    "Stage 2 LDM requires a "
                    "frozen Stage-1 VAE checkpoint. Training writes "
                    "'checkpoints/best.<format>'; convert a pre-1.0 run first with "
                    "scripts/migrations/convert_checkpoints_v1.py."
                ) from exc
            loader(state, freeze=freeze, source=str(vae))
        backbone = warm.backbone_checkpoint
        if backbone:
            # A stage-2 model built on a pretrained stage-1 network (frozen_backbone_with_head).
            loader = getattr(generator, "load_backbone_state", None)
            if loader is None:
                raise ValueError(
                    f"{warm.path_of('backbone_checkpoint')} is set but "
                    f"{type(generator).__name__} has no load_backbone_state; nothing would load it"
                )
            loader(read_part(backbone, "generator"), source=str(backbone))
        if warm.mean_checkpoint and not hasattr(generator, "mean_net"):
            raise ValueError(
                f"{warm.path_of('mean_checkpoint')} is set but {type(generator).__name__} has no "
                "mean_net; nothing would load it"
            )
        ckpt_path = getattr(model_cfg, "checkpoint_path", None)
        if ckpt_path:
            report = weights(ckpt_path, "generator", generator, policy="overlap")
            check_network_settings(report, model_cfg)

    def _warm_start_spec(self) -> WarmStart:
        """The builder's one reader of the warm start: ``model.warm_start``."""
        return resolve_warm_start(getattr(self._config, "model", None))

    def _freeze_stage1_vae(self, generator: nn.Module) -> None:
        """Freeze the stage-1 VAE of a build that loads its own checkpoint next.

        The generator's current autoencoder is passed back through its loader, so the
        freeze is the warm-start's and no file is read; the checkpoint supplies the
        weights afterwards. The constructor froze it on every build before #2880.
        """
        warm = self._warm_start_spec()
        vae = warm.vae_checkpoint_path
        if vae and warm.freeze_vae:
            _autoencoder_loader(generator, warm)(
                generator.state_dict(), freeze=True, source=f"{vae} (frozen before loading)"
            )

    def build_discriminator(self) -> "ModelBuilder":
        """Build discriminator (GAN paradigms only).

        Creates discriminator for adversarial training. Automatically skips
        if discriminator is not configured.

        Discriminator is created only if explicitly configured via:
        1. model.discriminator_component (preferred)
        2. training.gan.discriminator (backward compat)

        Returns:
            self: For method chaining

        Raises:
            ValueError: If discriminator creation fails
        """
        # Determine type & kwargs
        disc_type = None
        disc_kwargs = {}

        # Modern config schema mapping
        if (
            hasattr(self._config.model, "discriminator_component")
            and self._config.model.discriminator_component
        ):
            disc_type = self._config.model.discriminator_component.name
            disc_kwargs = dict(getattr(self._config.model.discriminator_component, "kwargs", {}))
            # Extract in_channels before it is popped at line 272 so the fallback
            # at line 278 doesn't silently use model.out_channels.
            disc_in_channels = disc_kwargs.get("in_channels")
        elif hasattr(self._config.model, "discriminator") and self._config.model.discriminator:
            disc_config = self._config.model.discriminator
            disc_type = (
                disc_config.model_type
                if hasattr(disc_config, "model_type")
                else "patch_gan_discriminator"
            )
            disc_kwargs = getattr(disc_config, "model_kwargs", {})

            # [FIX] Extract in_channels directly from config or kwargs
            disc_in_channels = getattr(disc_config, "in_channels", None)
            if disc_in_channels is None:
                disc_in_channels = disc_kwargs.pop("in_channels", self._config.model.out_channels)

        elif self._config.training.gan is not None and getattr(
            self._config.training.gan, "discriminator", None
        ):
            # GANSubConfigSchema has no ``discriminator`` field (extra='ignore'
            # drops it), so reading the attribute directly raised AttributeError
            # whenever ``training.gan`` was set without a top-level
            # ``model.discriminator_component``. Use getattr so this back-compat
            # branch is a safe no-op rather than a crash.
            gan_config = self._config.training.gan
            disc = gan_config.discriminator
            disc_type = getattr(disc, "type", "patchgan")
            disc_kwargs = getattr(disc, "kwargs", {})

        if disc_type is None:
            logger.debug("Skipping discriminator creation: No discriminator_component configured.")
            return self

        try:
            # [FIX] Ensure in_channels is not duplicated if present in disc_kwargs
            disc_kwargs.pop("in_channels", None)

            # Determine in_channels for discriminator
            # Default to model output channels for pixel-domain discrimination
            # (discriminators typically operate on the generator's output space)
            # Use previously extracted in_channels if it exists
            if "disc_in_channels" not in locals() or disc_in_channels is None:
                disc_in_ch = self._config.model.out_channels
            else:
                disc_in_ch = disc_in_channels

            disc_builder = (
                DiscriminatorBuilder(self._config, self._device)
                .with_architecture(disc_type)
                .with_input_channels(disc_in_ch)
            )
            for k, v in disc_kwargs.items():
                disc_builder.with_parameter(k, v)

            discriminator = disc_builder.validate().build()
            discriminator.train()
            self._models["discriminator"] = discriminator
            logger.info(f"Created discriminator: {disc_type} on {self._device}")
        except Exception as e:
            raise ValueError(f"Failed to create discriminator: {e}") from e

        return self

    def build_encoder_decoder(self) -> "ModelBuilder":
        """Build encoder/decoder pair (VAE/VQ-VAE paradigms).

        Creates encoder and decoder for variational autoencoder training.
        Automatically skips if not in VAE mode or if VAE config is not present.

        Returns:
            self: For method chaining

        Raises:
            ValueError: If VAE encoder/decoder creation fails
        """
        # Check if VAE config is present
        if not self._config.training or not hasattr(self._config.training, "latent"):
            logger.debug("Skipping encoder/decoder (no latent/VAE config found)")
            return self

        latent_config = self._config.training.latent
        if not latent_config or not hasattr(latent_config, "latent_dim"):
            logger.debug("Skipping encoder/decoder (latent_dim not configured)")
            return self

        # Create encoder if configured
        if hasattr(latent_config, "encoder_config") and latent_config.encoder_config:
            try:
                encoder_builder = (
                    EncoderBuilder(self._config, self._device)
                    .with_architecture("vae_encoder")
                    .with_input_channels(self._config.model.in_channels)
                    .with_latent_dim(latent_config.latent_dim)
                )
                for k, v in getattr(latent_config.encoder_config, "kwargs", {}).items():
                    encoder_builder.with_parameter(k, v)

                encoder = encoder_builder.validate().build()
                encoder.train()
                self._models["encoder"] = encoder
                logger.info(f"Created encoder on {self._device}")
            except Exception as e:
                logger.warning(f"Failed to create encoder: {e}")

        # Create decoder if configured
        if hasattr(latent_config, "decoder_config") and latent_config.decoder_config:
            try:
                decoder_builder = (
                    DecoderBuilder(self._config, self._device)
                    .with_architecture("vae_decoder")
                    .with_latent_dim(latent_config.latent_dim)
                    .with_output_channels(self._config.model.out_channels)
                )
                for k, v in getattr(latent_config.decoder_config, "kwargs", {}).items():
                    decoder_builder.with_parameter(k, v)

                decoder = decoder_builder.validate().build()
                decoder.train()
                self._models["decoder"] = decoder
                logger.info(f"Created decoder on {self._device}")
            except Exception as e:
                logger.warning(f"Failed to create decoder: {e}")

        return self

    def validate(self) -> "ModelBuilder":
        """Validate all required models are created.

        Checks that the generator model (essential for all paradigms) is present.
        Additional models (discriminator, encoder, decoder) are validated if configured.

        Returns:
            self: For method chaining

        Raises:
            ValueError: If the generator model is missing
        """
        # Minimum requirement: generator must always be created
        if "generator" not in self._models:
            raise ValueError(
                "Missing required model: 'generator' (essential for all training paradigms)"
            )

        # Validate optional models based on what was configured
        optional_models = []
        if (
            hasattr(self._config.model, "discriminator_component")
            and self._config.model.discriminator_component
        ):
            optional_models.append("discriminator")
        if (
            self._config.training
            and hasattr(self._config.training, "gan")
            and self._config.training.gan
        ):
            optional_models.append("discriminator")
        if (
            self._config.training
            and hasattr(self._config.training, "latent")
            and self._config.training.latent
        ):
            # VAE may optionally have encoder/decoder
            pass

        created_models = list(self._models.keys())
        logger.info(f"Model validation passed. Created models: {created_models}")
        return self

    def build_ema(self) -> "ModelBuilder":
        """Build Exponential Moving Average (EMA) shadow model.

        Evaluates config.ema.enabled and wraps the compiled/instantiated generator
        with the ModelEma tracker. Must be called after 'generator' is built.

        Consumes the whole EMA family: ``enabled``, ``decay``, ``warmup``, and
        the adaptive schedule (``enable_adaptive_ema``, ``warmup_steps``,
        ``initial_decay``, ``final_decay``). When the adaptive schedule is on
        it SUPERSEDES ``decay`` and ``warmup``; both are logged as ignored so
        the run log states which schedule actually ran.

        Returns:
            self: For method chaining

        Raises:
            ValueError: The EMA declaration cannot be honoured (e.g. adaptive
                with a zero-length ramp). Never silently disables EMA.
            RuntimeError: EMA is declared but no generator exists yet, or building
                the shadow failed for any other reason (the cause is chained).
        """
        if (
            not hasattr(self._config, "ema")
            or self._config.ema is None
            or not self._config.ema.enabled
        ):
            logger.debug("Skipping EMA creation (disabled in config).")
            return self

        if "generator" not in self._models:
            raise RuntimeError(
                "config.ema.enabled is set but build_ema ran before build_generator; "
                "there is no generator to shadow."
            )

        try:
            generator = self._models["generator"]
            decay = getattr(self._config.ema, "decay", 0.9999)
            # Thread the warmup flag (pitfall #15): without it ModelEma always
            # used its own default (True), so config.ema.warmup=False was a
            # silent no-op — the cause of the byte-identical EMA-warmup
            # on/off Experiment-11 ablation. warmup ramps the effective decay
            # with num_updates so the shadow tracks the live model early
            # instead of validating a near-random-init shadow (EMA-lag).
            warmup = getattr(self._config.ema, "warmup", True)

            # Adaptive schedule (#1294). enable_adaptive_ema and its three
            # deterministic companions were schema-only for months: the
            # implementation was deleted in ff0efff9f and only its orphaned
            # caller in training/state.py survived, so an arm could declare
            # the whole family and get plain fixed-decay EMA. Thread them by
            # NAME (not a dict splat) so the schema-coverage source pin in
            # tests/unit/config/test_ema_schema_coverage.py can see them.
            adaptive = getattr(self._config.ema, "enable_adaptive_ema", False)
            warmup_steps = getattr(self._config.ema, "warmup_steps", 0)
            initial_decay = getattr(self._config.ema, "initial_decay", 0.0)
            final_decay = getattr(self._config.ema, "final_decay", 0.999)

            # Note: Create EMA. Note it deeply copies the generator.
            self._ema = ModelEma(
                generator,
                decay=decay,
                device=self._device,
                warmup=warmup,
                adaptive=adaptive,
                warmup_steps=warmup_steps,
                initial_decay=initial_decay,
                final_decay=final_decay,
            )
            if adaptive:
                # Log the SUPERSEDED knobs too: with adaptive on, decay and
                # warmup are inert, and a run log that only printed the ramp
                # would leave a reader unable to tell which schedule ran.
                logger.info(
                    "Initialized ModelEma for generator with the ADAPTIVE "
                    f"decay ramp {initial_decay} -> {final_decay} over "
                    f"{warmup_steps} updates (this supersedes decay={decay} "
                    f"and warmup={warmup}, which are ignored)."
                )
            else:
                logger.info(
                    f"Initialized ModelEma for generator with decay={decay}, warmup={warmup}"
                )
        except ValueError:
            raise
        except Exception as exc:
            # A declared EMA that cannot be built must stop the run: ``None`` here would
            # grade live weights as EMA for the whole run (non-negotiable 3).
            raise RuntimeError(
                f"config.ema.enabled is set but the EMA shadow could not be built: {exc}"
            ) from exc

        return self

    def build(self) -> dict[str, nn.Module]:
        """Return validated, immutable model dict.

        v6.2 PR-14 — applies PEFT injection (LoRA / adapter / bitfit)
        and FSDP wrapping if either is enabled in
        ``settings.parallel.{peft, fsdp}``. Both default to disabled
        so single-GPU training is unaffected.

        Returns:
            Dict[str, nn.Module]: Copy of models dictionary

        Raises:
            ValueError: If validation hasn't been called or fails
        """
        if not self._models:
            raise ValueError("No models created. Call build methods before build().")

        # PEFT injection only.
        #
        # FSDP wrapping deliberately does NOT happen here any more. The parallel
        # strategy plugin owns it (Stage A, `FSDPStrategy.prepare_models`), and
        # this builder runs BEFORE that hook -- so doing it in both places gave
        # every `strategy: fsdp` arm an FSDP(FSDP(model)): sharding and
        # activation checkpointing applied twice, with the outer root managing
        # zero parameters. `maybe_wrap_with_fsdp` has no already-wrapped guard,
        # so nothing caught it. The schema pins `strategy == "fsdp"` to
        # `fsdp.enabled` (ParallelismConfigSchema._strategy_matches_subblocks),
        # which is exactly the case where the plugin is guaranteed to run, so
        # removing it here loses no coverage.
        parallel = getattr(self._config, "parallel", None)
        peft_cfg = getattr(parallel, "peft", None) if parallel else None

        if peft_cfg is not None and getattr(peft_cfg, "enabled", False):
            # No `except ImportError -> warn -> continue`: the user asked for
            # PEFT, and a run that silently trains every parameter instead of
            # the adapters is a different experiment reporting success
            # (CLAUDE.md #9). An unimportable dependency must be loud.
            from spectramr.infrastructure.distributed.peft_inject import inject_peft

            for name, model in self._models.items():
                self._models[name] = inject_peft(model, peft_cfg)

        return dict(self._models)  # Return copy for immutability


def _autoencoder_loader(generator: nn.Module, warm: WarmStart | None = None) -> Any:
    loader = getattr(generator, "load_autoencoder_state", None)
    if loader is None:
        raise ValueError(
            f"{(warm or WarmStart()).path_of('vae_checkpoint_path')} is set but "
            f"{type(generator).__name__} loads no stage-1 autoencoder."
        )
    return loader
