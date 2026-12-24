"""The k-space U-Net downsample block."""

import torch
from torch import nn

from spectramr.models.blocks.attention import (
    IdentityAtInitAttention,
)
from spectramr.models.blocks.attention_domains import (
    validate_feature_domain,
)
from spectramr.models.blocks.complex_channel_gain import ComplexChannelGain
from spectramr.models.blocks.dual_domain import DualDomainBlock
from spectramr.models.blocks.kspace_attention_registry import (
    AttentionSite,
    build_kspace_attention,
)
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.activations import (
    _resolve_activation,
)
from spectramr.models.generators.kspace_cold_diffusion.unet_blocks.crop_pad import KSpaceCrop
from spectramr.models.layers.complex_conv import ComplexConv2d


class KSpaceDownsampleBlock(nn.Module):
    """Downsampling block for k-space U-Net."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: str = "leaky_relu",
        use_complex_conv: bool = False,
        time_embedding_dim: int | None = None,
        padding_mode: str = "circular",
        kan_dual_domain_kwargs: dict | None = None,
        *,
        attention_type: str,
        feature_domain: str,
    ):
        """
        Args:
            kan_dual_domain_kwargs (dict | None): Hyperparams forwarded to
                KANGatedDualDomainAttention when attention_type='kan_dual_domain'.
            attention_type (str): A registered k-space attention name.
            feature_domain (str): Domain of the feature maps flowing through
                this block ("kspace" | "image"), derived from
                ``force_pure_kspace`` by ``FourierBridgeNetwork``. Forwarded
                to the domain-sensitive sub-blocks (DualDomainBlock and the
                dual-domain attention family) so their internal FFTs are
                oriented correctly. Raises on unknown values.
        """
        super().__init__()
        self._kan_dual_domain_kwargs = dict(kan_dual_domain_kwargs or {})
        self.feature_domain = validate_feature_domain(feature_domain)

        # Time embedding projection
        self.time_gain = None
        if time_embedding_dim is not None:
            self.time_gain = ComplexChannelGain(
                time_embedding_dim, out_channels, interleaved=use_complex_conv
            )

        # Adapter for DualDomainBlock channel matching
        if in_channels != out_channels:
            if use_complex_conv:
                self.adapter = ComplexConv2d(in_channels // 2, out_channels // 2, 1, bias=False)
            else:
                self.adapter = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        else:
            self.adapter = nn.Identity()

        # Dual Domain Block for processing
        self.unet_block = DualDomainBlock(
            out_channels,
            activation=_resolve_activation(activation, out_channels),
            use_complex_conv=use_complex_conv,
            time_embedding_dim=time_embedding_dim,
            feature_domain=self.feature_domain,
        )

        if use_complex_conv:
            self.downsample = nn.Sequential(
                ComplexConv2d(
                    out_channels // 2,
                    out_channels // 2,
                    3,
                    stride=1,
                    padding=1,
                    padding_mode=padding_mode,
                    bias=False,
                ),
                KSpaceCrop(scale_factor=2),
            )
        else:
            self.downsample = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, 3, 1, 1),
                KSpaceCrop(scale_factor=2),
            )

        # F14 re-evaluated (2026-05-23): the prior guard raised here for
        # ``use_complex_conv`` + any real-valued attention, on the theory
        # that a true-complex tensor would hit a real bias. That premise
        # is false for this generator — ComplexConv2d (complex_conv.py:194)
        # and ComplexActivation (activation.py:44) both emit the
        # interleaved-real [B, 2C, H, W] layout, so every attention block
        # (incl. the phase-aware KAN / WaveletFreq novelty blocks) receives
        # interleaved-real and forwards cleanly. The real ``Input type
        # complex<float>`` crash lived in the separate image_cold_diffusion
        # path (ImageColdDiffusionUNet), which never uses these blocks.
        # Unsupported attention_type values still fail loud in
        # build_kspace_attention. See docs/smoke_audit_20260523_fixes.rst.
        # ``zero_init_output=False``: IdentityAtInitAttention below is the ONE owner
        # of identity-at-init here, and stacking the block's own zero-init under it
        # freezes every parameter at an exact saddle (issue #471, non-negotiable 17).
        self.attention = build_kspace_attention(
            attention_type,
            AttentionSite(out_channels, self.feature_domain, time_embedding_dim, use_complex_conv),
            self._kan_dual_domain_kwargs,
            position="down",
        )

        # Every block starts at an EXACT identity (rho = 1.000) so the shootout's
        # arm-vs-arm delta is the learned mechanism, not eight different effective
        # initialisations. Only 3 of the 8 blocks honoured that on their own --
        # kan_dual_domain ran 7-9x at init and this call site is REPLACE, not
        # residual. gamma=1 reproduces the raw block exactly, so nothing is lost.
        # Issue #471; see docs/attention_wiring_audit.rst.
        if not isinstance(self.attention, nn.Identity):
            self.attention = IdentityAtInitAttention(self.attention)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.adapter(x)

        # Phase-preserving multiplicative conditioning (see ComplexChannelGain).
        if self.time_gain is not None:
            x = self.time_gain(x, t_emb)

        x = self.unet_block(x, t_emb)
        skip = x  # Save for skip connection

        # IdentityAtInitAttention forwards t_emb and mask only to blocks whose
        # signature declares them, by NAME (detected once at construction). The
        # isinstance check this replaced would silently drop t_emb for any new
        # time-conditioned block, and positional arity cannot tell the two apart.
        if not isinstance(self.attention, nn.Identity):
            x = self.attention(x, t_emb, mask=mask)

        x = self.downsample(x)
        return x, skip
