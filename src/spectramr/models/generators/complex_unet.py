"""Complex U-Net Generator
=======================

A U-Net variant that strictly operates in the complex domain using ComplexConv2d
and complex-aware activations (ModReLU).

Designed for pure k-space processing where phase preservation is critical.
"""

import logging
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from spectramr.models.blocks.attention_domains import validate_feature_domain
from spectramr.models.blocks.attention_plan import AttentionRefusal, attention_plan
from spectramr.models.blocks.complex_channel_gain import ComplexChannelGain
from spectramr.models.blocks.contrast_conditioning import fuse_contrast_embedding
from spectramr.models.blocks.kspace_attention_registry import AttentionSite, build_kspace_attention
from spectramr.models.blocks.kspace_geometry_gain import KSpaceGeometryGain
from spectramr.models.blocks.radial_band_tokens import RadialBandTokens
from spectramr.models.blocks.radial_band_tokens_defaults import DEFAULT_MAX_LOG_SCALE
from spectramr.models.blocks.timestep_embedding import (
    private_sinusoid_frequencies,
    sinusoidal_timestep_embedding,
    validate_timestep_scale,
)
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.down_block import (
    KSpaceDownsampleBlock,
)
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.unet_block import KSpaceUNetBlock
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.up_block import (
    KSpaceUpsampleBlock,
)
from spectramr.models.generators.kwarg_namespace import keys_with_prefix
from spectramr.models.interfaces.bottleneck import BottleneckLayout
from spectramr.models.layers.complex_conv import ComplexConv2d
from spectramr.models.layers.complex_norm import ComplexRMSNorm
from spectramr.models.registry import register_model

logger = logging.getLogger(__name__)

# Advertised values for the ``kspace_feature_norm`` model_kwarg. Validated at
# build (pitfall #15): an unknown value RAISES rather than silently no-op'ing.
_VALID_KSPACE_FEATURE_NORMS = ("none", "rms")


class ComplexTimeInjection(nn.Module):
    """Injects time embedding into complex feature maps.

    Projects a real-valued time embedding into complex space (real + imaginary channels)
    and adds it to the feature map.

    attributes:
        proj (nn.Sequential): Projection MLP from time_dim to 2*channels.
    """

    def __init__(self, channels: int, time_emb_dim: int):
        """Initialize the time injection module.

        Args:
            channels: Number of complex channels (tensor dim = 2*channels).
            time_emb_dim: Dimension of the input time embedding.
        """
        super().__init__()
        # Time embedding is real, but we need to inject it into complex features
        # We project time to 2*channels (real+imag) and add it
        self.proj = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, channels * 2))

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Complex feature map of shape (B, 2*C, H, W).
            emb: Time embedding tensor of shape (B, time_dim).

        Returns:
            torch.Tensor: Feature map with time embedding added (B, 2*C, H, W).
        """
        # Project: (B, time_dim) -> (B, 2*C)
        t_emb = self.proj(emb)
        # Reshape for broadcasting: (B, 2*C, 1, 1)
        t_emb = t_emb[:, :, None, None]
        return x + t_emb


@register_model(
    name="complex_unet",
    training_mode="diffusion",
    spatial_dims=(2,),
    input_domain="kspace",
    output_domain="kspace",
    accepts_complex=True,
    expects_real_imag_interleaved=True,
)
class ComplexUNet(nn.Module):
    """U-Net that enforces Complex algebra throughout the network.

    This architecture avoids the "Real-Valued Fallacy" by ensuring that feature maps
    rotate correctly in the complex plane rather than mixing real/imaginary components
    arbitrarily. It uses `ComplexConv2d` and `ModReLU` (modulus activation).

    Architecture:
        - Input: Pure K-Space (B, 2*C, H, W)
        - Encoder: `KSpaceDownsampleBlock` (ComplexConv + ModReLU)
        - Bottleneck: `KSpaceUNetBlock` (ComplexConv + ModReLU)
        - Decoder: `KSpaceUpsampleBlock` (Transposed ComplexConv + ModReLU)
        - Output: Pure K-Space (B, 2*C, H, W)

    Attributes:
        in_channels (int): Number of input complex channels.
        out_channels (int): Number of output complex channels.
        features (Tuple[int, ...]): Number of features at each U-Net level.
        time_embedding_dim (int): Dimension of time embedding.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        features: tuple[int, ...] = (32, 64, 128, 256),
        time_embedding_dim: int = 256,
        img_size: int | tuple[int, int] = (256, 256),
        padding_mode: str = "zeros",
        feature_domain: str = "kspace",
        **kwargs: Any,
    ):
        """Initialize the Complex U-Net.

        Args:
            in_channels: Number of input channels (complex).
            out_channels: Number of output channels (complex).
            features: Tuple defining the number of features at each depth.
            time_embedding_dim: Dimensionality of the time embedding.
            img_size: Target image size (unused, kept for factory compatibility).
            feature_domain: Domain of the feature maps this U-Net consumes,
                ``"kspace"`` or ``"image"``. ``FourierBridgeNetwork`` derives
                it from ``force_pure_kspace`` and always passes it explicitly;
                the default matches the registered ``input_domain="kspace"``
                contract for direct registry construction. Forwarded to every
                down/up block so domain-sensitive sub-blocks (DualDomainBlock
                + the dual-domain attention family) orient their internal
                FFTs correctly. Raises on unknown values.
            **kwargs: Additional keyword arguments (attention_type, num_contrasts, etc.).
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.features = features
        self.time_embedding_dim = time_embedding_dim
        self.feature_domain = validate_feature_domain(feature_domain)
        # The "no max_timesteps" check in forward() runs once per instance, not per step.
        self._warned_no_max_timesteps = False

        # Inter-layer scale control. The pure-k-space backbone has no normalization
        # (spatial BN/GN flatten the 1/f spectrum), so activation magnitude drifts
        # over training into the experiment_11 measurement-independent collapse.
        # ``rms`` inserts a phase-/spectrum-preserving ComplexRMSNorm at every
        # stage boundary; ``none`` (default) keeps the backbone byte-identical.
        # Validate + raise on unknown (pitfall #15).
        self.kspace_feature_norm = str(kwargs.pop("kspace_feature_norm", "none")).lower()
        if self.kspace_feature_norm not in _VALID_KSPACE_FEATURE_NORMS:
            raise ValueError(
                f"kspace_feature_norm must be one of {_VALID_KSPACE_FEATURE_NORMS}, "
                f"got {self.kspace_feature_norm!r}."
            )

        # The down/up blocks build ``plan.block``; a bottleneck attention (CC-OLMPA) leaves them none.
        # ``bridge_out_channels`` is set only by the Fourier-bridge builder; a bare network plans None.
        plan = attention_plan(
            "complex_unet",
            kwargs.pop("attention_type", None),
            force_pure_kspace=self.feature_domain == "kspace",
            use_complex_conv=True,
            out_channels=kwargs.pop("bridge_out_channels", None),
        )
        if isinstance(plan, AttentionRefusal):
            raise ValueError(f"ComplexUNet: {plan.reason}")
        self.use_cc_olmpa = plan.bottleneck == "cross_contrast_olmpa"
        self._block_attention_type = plan.block
        # Hyperparams forwarded to KANGatedDualDomainAttention when the
        # block-level attention is 'kan_dual_domain'.
        self._kan_dual_domain_kwargs = kwargs.pop("kan_dual_domain_kwargs", None) or {}

        # Initial projection
        # Input is (B, in_channels, H, W) real-interleaved -> (B, features[0]*2, H, W) real-interleaved
        # Note: ComplexConv2d expects complex_in_channels, complex_out_channels.
        # in_channels is the total real channel count (e.g. 8 for 4 coils).
        # bias=False: k-space constant term creates spatial Dirac delta singularity (Hammernik et al. 2018)
        self.initial_conv = ComplexConv2d(
            in_channels // 2,
            features[0],  # Complex channels
            kernel_size=3,
            padding=1,
            padding_mode=padding_mode,
            bias=False,
        )

        # Encoder
        self.downs = nn.ModuleList()
        current_channels = features[0]
        for feature in features[1:]:
            self.downs.append(
                KSpaceDownsampleBlock(
                    in_channels=current_channels * 2,  # Block expects REAL channels count (2*C)
                    out_channels=feature * 2,  # Block expects REAL channels count
                    use_complex_conv=True,
                    activation="modrelu",
                    time_embedding_dim=time_embedding_dim,
                    attention_type=self._block_attention_type,
                    padding_mode=padding_mode,
                    kan_dual_domain_kwargs=self._kan_dual_domain_kwargs,
                    feature_domain=self.feature_domain,
                )
            )
            current_channels = feature

        # Bottleneck
        bottleneck_out_channels = current_channels * 2 * 2  # real channel count
        self.bottleneck = KSpaceUNetBlock(
            in_channels=current_channels * 2,
            out_channels=bottleneck_out_channels,
            use_complex_conv=True,
            activation="modrelu",
            padding_mode=padding_mode,
        )
        # The bottleneck was the one stage without timestep conditioning.
        self.bottleneck_gain = ComplexChannelGain(time_embedding_dim, current_channels * 2)

        # CC-OLMPA: the bottleneck attends to the source contrast, which is the leading
        # ``reference_channels`` of the input. Every trunk channel mixes both contrasts,
        # so the source is encoded by its own branch, cropped onto the trunk's grid (#3032).
        reference_channels = int(kwargs.pop("reference_channels", 0) or 0)
        self.reference_channels = reference_channels if self.use_cc_olmpa else 0
        self.ref_encoder: nn.ModuleList | None = None
        if self.use_cc_olmpa:
            if reference_channels <= 0 or reference_channels % 2:
                raise ValueError(
                    "ComplexUNet: attention_type 'cross_contrast_olmpa' attends to the source "
                    "contrast and needs an even model.model_kwargs.reference_channels > 0 with "
                    f"data.pairing.source_layout: separate; got {reference_channels}. Without "
                    "a source there is nothing to attend to (#3032)."
                )
            if reference_channels >= in_channels:
                raise ValueError(
                    f"ComplexUNet: reference_channels={reference_channels} leaves no target "
                    f"channels in in_channels={in_channels}."
                )
            ref_stages: list[nn.Module] = [
                ComplexConv2d(
                    reference_channels // 2,
                    features[0],
                    kernel_size=3,
                    padding=1,
                    padding_mode=padding_mode,
                    bias=False,
                )
            ]
            ref_ch = features[0]
            for feature in features[1:]:
                ref_stages.append(
                    KSpaceDownsampleBlock(
                        in_channels=ref_ch * 2,
                        out_channels=feature * 2,
                        use_complex_conv=True,
                        activation="modrelu",
                        time_embedding_dim=None,  # fully sampled, so timestep-free
                        attention_type="none",
                        padding_mode=padding_mode,
                        feature_domain=self.feature_domain,
                    )
                )
                ref_ch = feature
            ref_stages.append(
                ComplexConv2d(ref_ch, bottleneck_out_channels // 2, kernel_size=1, bias=False)
            )
            self.ref_encoder = nn.ModuleList(ref_stages)
            self.cc_olmpa = build_kspace_attention(
                plan.bottleneck,
                AttentionSite(bottleneck_out_channels, self.feature_domain, None, True),
                {"phase_safe_dim": kwargs.pop("phase_safe_dim", 128)},
                position="bottleneck",
            )
        else:
            self.cc_olmpa = None

        # Decoder
        self.ups = nn.ModuleList()
        reversed_features = list(reversed(features))
        current_dec_channels = current_channels * 2 * 2  # Bottleneck output (real)

        for i in range(len(features)):
            target_feature = reversed_features[i]  # complex count
            self.ups.append(
                KSpaceUpsampleBlock(
                    in_channels=current_dec_channels,
                    out_channels=target_feature * 2,
                    use_complex_conv=True,
                    activation="modrelu",
                    time_embedding_dim=time_embedding_dim,
                    attention_type=self._block_attention_type,
                    padding_mode=padding_mode,
                    kan_dual_domain_kwargs=self._kan_dual_domain_kwargs,
                    feature_domain=self.feature_domain,
                )
            )
            current_dec_channels = target_feature * 2

        # Final projection
        # bias=False: k-space constant term creates spatial Dirac delta singularity (Hammernik et al. 2018)
        self.final_conv = ComplexConv2d(
            features[0],
            out_channels // 2,  # out_channels is total real count
            kernel_size=1,
            padding=0,
            padding_mode=padding_mode,
            bias=False,
        )

        # Per-stage inter-layer normalization (phase-/spectrum-preserving). One
        # ComplexRMSNorm per stage boundary keyed to that stage's complex channel
        # count; ``none`` builds Identity so the forward is byte-identical. The
        # final_conv output is deliberately NOT normalized — its scale is owned by
        # the loss / data-consistency / output_kspace_clip_ratio path.
        self.norm_initial = self._make_stage_norm(features[0])
        self.norm_downs = nn.ModuleList(self._make_stage_norm(f) for f in features[1:])
        self.norm_bottleneck = self._make_stage_norm(features[-1] * 2)
        self.norm_ups = nn.ModuleList(self._make_stage_norm(f) for f in reversed(features))

        # Time Embedding MLP (Standard Sinusoidal Projection)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embedding_dim, time_embedding_dim * 4),
            nn.SiLU(),
            nn.Linear(time_embedding_dim * 4, time_embedding_dim),
        )

        # Off unless a caller opts in via set_grad_checkpointing(); the default
        # forward must stay allocation-identical to the pre-checkpointing one.
        self.grad_checkpointing = False

        # [RADIAL BAND TOKENS] Opt-in per-annulus, per-rung conditioning read at
        # every up-step, where the radial attenuation is introduced (#2117).
        # Built LAST: a module constructed earlier consumes RNG draws and shifts
        # every later init, so the arm would stop being bit-identical to its
        # control for a reason unrelated to the mechanism. Literal pop keys, never
        # a loop -- constructor_schema harvests those literals.
        bands = int(kwargs.pop("radial_band_tokens_bands", 0) or 0)
        rungs = kwargs.pop("radial_band_tokens_rungs", None)
        token_dim = int(kwargs.pop("radial_band_tokens_dim", 64))
        max_log = float(kwargs.pop("radial_band_tokens_max_log", DEFAULT_MAX_LOG_SCALE))
        self.radial_band_tokens = self._build_band_tokens(
            bands, rungs, token_dim, max_log, features, kwargs
        )
        # Geometry planes as a per-bin gain at every stage, never as input channels:
        # an additive plane is a measurement-independent k-space term (see the block).
        geometry_planes = int(kwargs.pop("kspace_geometry_gain_planes", 0) or 0)
        if geometry_planes and self.feature_domain != "kspace":
            raise ValueError(
                "ComplexUNet: kspace_geometry_gain_planes needs feature_domain='kspace'; "
                f"the planes index k-space bins, not {self.feature_domain!r} pixels."
            )
        self.geometry_gain = (
            KSpaceGeometryGain(
                geometry_planes,
                (features[0], *features[1:], features[-1] * 2, *reversed(features)),
            )
            if geometry_planes
            else None
        )

    def _build_band_tokens(
        self,
        bands: int,
        rungs: Any,
        token_dim: int,
        max_log: float,
        features: tuple[int, ...],
        leftover_kwargs: dict[str, Any],
    ) -> RadialBandTokens | None:
        """The block, or ``None``, refusing a knob in its namespace it cannot read.

        This constructor ends in ``**kwargs``, so a misspelled knob is otherwise
        absorbed and the arm runs as its control silently: the advertised-options
        audit skips a signature carrying ``**kwargs``, and the inert-knob scan
        sees declared parameters only.
        """
        unknown = keys_with_prefix(leftover_kwargs, "radial_band_tokens")
        if unknown:
            raise ValueError(
                f"ComplexUNet: unrecognised radial band token knob(s) {unknown}. A knob in "
                "this namespace that nothing reads is indistinguishable from one that works."
            )
        if not bands:
            return None
        if self.feature_domain != "kspace":
            raise ValueError(
                "ComplexUNet: radial_band_tokens_bands needs feature_domain='kspace'; a "
                f"radial annulus is not defined on {self.feature_domain!r} feature maps."
            )
        if rungs is None:
            raise ValueError(
                "ComplexUNet: radial_band_tokens_bands was declared without a rung count. "
                "The generator derives it from num_timesteps; a direct caller must pass "
                "radial_band_tokens_rungs so the bank cannot disagree with the process."
            )
        return RadialBandTokens(
            level_channels=tuple(reversed(features)),
            n_bands=bands,
            n_rungs=int(rungs),
            token_dim=token_dim,
            max_log_scale=max_log,
        )

    def _up_step(
        self,
        level: int,
        trunk: torch.Tensor,
        skip: torch.Tensor,
        emb: torch.Tensor | None,
        mask: torch.Tensor | None,
        rung: torch.Tensor,
        full_size: tuple[int, int],
    ) -> torch.Tensor:
        """One up-step, band tokens applied AFTER the stage norm -- before it,
        ``ComplexRMSNorm``'s per-sample scalar divides the contribution back out.
        """
        out = self.norm_ups[level](self.ups[level](trunk, skip, emb, mask))
        return self.radial_band_tokens(out, rung, level=level, full_size=full_size)

    def _encode_reference(self, x: torch.Tensor) -> torch.Tensor:
        """Encode the leading ``reference_channels`` of ``x`` to the bottleneck grid."""
        if self.ref_encoder is None:
            raise RuntimeError("ComplexUNet: no reference encoder; CC-OLMPA was not built.")
        ref = self.ref_encoder[0](x[:, : self.reference_channels])
        for stage in self.ref_encoder[1:-1]:
            ref, _ = stage(ref)
        return self.ref_encoder[-1](ref)

    def _geometry(
        self, features: torch.Tensor, geometry: torch.Tensor | None, stage: int
    ) -> torch.Tensor:
        """Apply the stage's geometry gain, after its norm, when one was built."""
        if self.geometry_gain is None or geometry is None:
            return features
        return self.geometry_gain(features, geometry, stage)

    def bottleneck_module(self) -> nn.Module:
        """The post-norm bottleneck (``ExposesBottleneck``): an identity when the norm is off."""
        return self.norm_bottleneck

    def bottleneck_layout(self) -> BottleneckLayout:
        """``ComplexConv2d`` features are real tensors interleaved ``[r0, i0, r1, i1, ...]``."""
        return "interleaved_complex"

    def _make_stage_norm(self, complex_channels: int) -> nn.Module:
        """ComplexRMSNorm for ``kspace_feature_norm='rms'``, else identity."""
        if self.kspace_feature_norm == "rms":
            return ComplexRMSNorm(complex_channels)
        return nn.Identity()

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        """Trade recompute for activation memory on the encoder/bottleneck/decoder.

        This is the hook ``ModelBuilder`` probes for when
        ``optimization.gradient.enable_checkpointing`` is set
        (``infrastructure/training/builders/model_builder.py``). Without it the
        builder falls through to a generic wrapper that only matches
        ``nn.Conv2d``/``nn.Linear``/``nn.BatchNorm2d`` — which on this network is
        30 of 159 leaf modules and **3.1 % of the parameter mass**, because the
        54 ``ComplexConv2d`` layers that carry the model are not ``nn.Conv2d``
        subclasses. The segments checkpointed here (``downs`` + ``bottleneck`` +
        ``ups``) are 99.4 % of the parameters.

        Granularity is the whole point: wrapping an individual convolution saves
        nothing, because a single layer has no interior to discard. Wrapping a
        *block* lets autograd drop every intermediate between the block's input
        and its output and regenerate them during backward.

        Args:
            enable: Whether to checkpoint the block calls in :meth:`forward`.
        """
        self.grad_checkpointing = bool(enable)

    def _checkpointing_active(self) -> bool:
        """Whether this forward should actually checkpoint.

        Recompute only pays for itself when a backward pass will follow. Under
        ``eval()``/``no_grad`` — notably the 28-step reverse sampler used for
        validation — checkpointing would re-run every block for nothing, so the
        plain path is taken instead.
        """
        return self.grad_checkpointing and self.training and torch.is_grad_enabled()

    def _get_sinusoidal_embedding(self, timesteps: torch.Tensor, dim: int) -> torch.Tensor:
        """Generate sinusoidal timestep embeddings."""
        half_dim = dim // 2
        freqs = private_sinusoid_frequencies(half_dim, timesteps.device)
        emb = timesteps[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb

    def forward(
        self, x: torch.Tensor, timesteps: torch.Tensor | None = None, **kwargs: Any
    ) -> torch.Tensor:
        """Forward pass."""
        t_emb = None
        scale = validate_timestep_scale(kwargs.get("timestep_scale", "unit_interval"))
        if timesteps is not None and scale == "integer":
            # The private sinusoid rounds differently from the canonical owner (up to
            # 1.9e-6 on 23% of entries), so integer keeps it and trained checkpoints
            # keep their exact codes (#2315).
            t_emb = self.time_mlp(
                self._get_sinusoidal_embedding(timesteps.float(), self.time_embedding_dim)
            )
        elif timesteps is not None and scale != "unit_interval":
            # A derived ladder has no trained predecessor, so it resolves through the
            # canonical owner and needs the horizon it is derived from.
            t_emb = self.time_mlp(
                sinusoidal_timestep_embedding(
                    timesteps,
                    self.time_embedding_dim,
                    max_timesteps=kwargs.get("max_timesteps"),
                    scale=scale,
                )
            )
        elif timesteps is not None:
            # Normalise per-sample by the declared horizon, never by what else
            # shares the batch: gating the division on the batch maximum
            # embedded the reverse sampler's uniform t=1 as 1.0, the code for
            # the LAST rung, while the same t=1 scaled correctly in training
            # whenever a larger t happened to share its batch.
            max_t = kwargs.get("max_timesteps")
            if max_t is None:
                # The legacy 1000-step ceiling stands in for an undeclared horizon and is
                # logged once (one host sync, first eager call) unless t is all zero -- the
                # reconstruction seam's constant, which scales to 0 under any horizon.
                if not self._warned_no_max_timesteps and not torch.compiler.is_compiling():
                    self._warned_no_max_timesteps = True
                    if bool(timesteps.any()):
                        logger.warning(
                            "[ComplexUNet] No max_timesteps supplied; assuming the "
                            "legacy 1000-step ceiling (suppressing further "
                            "occurrences for this instance). Pass "
                            "max_timesteps=<diffusion horizon> to condition on the "
                            "arm's actual schedule."
                        )
                max_t = 1000.0
            elif max_t <= 0:
                raise ValueError(
                    f"ComplexUNet received max_timesteps={max_t!r}; it must be "
                    "a positive diffusion horizon, not a value to guess around."
                )
            timesteps_scaled = timesteps.float() / float(max_t)

            # [STABILIZATION FIX] Use proper sinusoidal embeddings
            t_sin = self._get_sinusoidal_embedding(timesteps_scaled, self.time_embedding_dim)
            t_emb = self.time_mlp(t_sin)

        # The acquisition mask reaches the attention blocks as a forward argument
        # rather than module state, so a block that consumes it is unit-testable in
        # isolation. It is the FULL-resolution mask: each block center-crops it onto
        # its own grid, matching the KSpaceCrop the encoder downsamples with.
        mask = kwargs.get("mask")
        geometry = kwargs.get("geometry")
        if (geometry is None) != (self.geometry_gain is None):
            raise ValueError(
                "ComplexUNet: geometry planes and kspace_geometry_gain_planes must come "
                f"together; got planes={geometry is not None}, gain built="
                f"{self.geometry_gain is not None}."
            )

        combined_emb = fuse_contrast_embedding(
            t_emb, kwargs.get("contrast_emb"), owner="ComplexUNet"
        )

        # Initial Conv (normalized once, reused as the deepest skip)
        x_start = self._geometry(self.norm_initial(self.initial_conv(x)), geometry, 0)

        ckpt = self._checkpointing_active()

        # Encoder, bottleneck and decoder all see time + contrast; an encoder fed the
        # time embedding alone left every skip feature contrast-blind.
        skips = [x_start]
        current = x_start
        for idx, down_block in enumerate(self.downs):
            if ckpt:
                current, skip = checkpoint(
                    down_block, current, combined_emb, mask, use_reentrant=False
                )
            else:
                current, skip = down_block(current, combined_emb, mask)
            current = self._geometry(self.norm_downs[idx](current), geometry, idx + 1)
            skips.append(skip)

        current = self.bottleneck_gain(current, combined_emb)
        if ckpt:
            current = self.norm_bottleneck(
                checkpoint(self.bottleneck, current, use_reentrant=False)
            )
        else:
            current = self.norm_bottleneck(self.bottleneck(current))

        up_stage = len(self.downs) + 2
        current = self._geometry(current, geometry, up_stage - 1)

        # CC-OLMPA: the trunk (query) attends to the encoded source (key/value).
        if self.cc_olmpa is not None:
            B, C, H, W = current.shape
            target_seq = current.reshape(B, C, H * W).permute(0, 2, 1)
            source_seq = self._encode_reference(x).reshape(B, C, H * W).permute(0, 2, 1)
            attended = self.cc_olmpa(target_seq, source_seq, grid=(H, W))
            current = attended.permute(0, 2, 1).reshape(B, C, H, W) + current

        # Decoder
        if self.radial_band_tokens is not None and timesteps is None:
            raise ValueError(
                "ComplexUNet: the radial band tokens are rung-indexed, but this forward "
                "received no timesteps. A bank silently defaulted to rung 0 is a global "
                "embedding that still reports as wired."
            )
        full_size = (x.shape[-2], x.shape[-1])
        for i, up_block in enumerate(self.ups):
            skip = skips[-(i + 1)]
            if self.radial_band_tokens is not None:
                # One checkpointed unit so the per-level scale tensor is
                # recomputed, not retained; widened only when the block is built,
                # so an arm without it keeps the boundary its tests measured.
                args = (i, current, skip, combined_emb, mask, timesteps, full_size)
                current = (
                    checkpoint(self._up_step, *args, use_reentrant=False)
                    if ckpt
                    else self._up_step(*args)
                )
                current = self._geometry(current, geometry, up_stage + i)
                continue
            if ckpt:
                block_out = checkpoint(
                    up_block, current, skip, combined_emb, mask, use_reentrant=False
                )
            else:
                block_out = up_block(current, skip, combined_emb, mask)
            current = self._geometry(self.norm_ups[i](block_out), geometry, up_stage + i)

        # Final Output
        out = self.final_conv(current)
        return torch.as_tensor(out)
