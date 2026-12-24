"""HAT -- Hybrid Attention Transformer (Chen et al., CVPR 2023) over k-space.

HAT's claim is that window self-attention alone activates too few input pixels,
so each block runs window attention **and** a convolutional channel-attention
branch over the same features and adds them. Unlike DiT and U-ViT this trunk
never patchifies: it works at full resolution, which suits k-space, where
downsampling by a patch stride throws away the outer frequencies that carry edge
detail.

As published, the window attention carries a relative-position bias and every
second block shifts its windows by half a window, so information crosses window
borders. The overlapping cross-attention block (OCAB) and the residual-group
hierarchy are not implemented.

Published as a super-resolution network with no time input. The diffusion
adaptation here is a zero-initialised FiLM from the shared timestep embedding on
every block's branch input -- deliberately not adaLN-Zero gating, so this arm and
:mod:`dit_backbone` differ in trunk rather than in two things at once.

Windowing comes from ``models.blocks.swin_windows``, the documented single owner;
seven divergent copies of ``window_partition`` exist in this tree and picking one
of the others would silently change the geometry (non-negotiable 17).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from spectramr.models.blocks.attention import ChannelAttention
from spectramr.models.blocks.grad_checkpointing import GradCheckpointingMixin
from spectramr.models.blocks.swin_windows import (
    ShiftedWindowMaskCache,
    relative_position_index,
    window_partition,
    window_reverse,
)
from spectramr.models.generators.diffusion_transformer_stem import (
    TimeConditioning,
    TokenAttention,
    adaln_projection,
    apply_contrast_conditioning,
    build_contrast_projection,
)
from spectramr.models.generators.diffusion_transformer_views import CrossDomainLift
from spectramr.models.generators.transformer_arch_version import stamp_transformer_arch
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model


class HybridAttentionBlock(nn.Module):
    """(Shifted) window self-attention summed with a convolutional channel-attention branch.

    ``cab_weight`` is the paper's alpha: the conv branch is a small correction to
    the attention branch, not an equal partner, and at 1.0 it drowns it.
    """

    def __init__(
        self, dim: int, heads: int, window_size: int, cab_weight: float, shift_size: int = 0
    ):
        super().__init__()
        if shift_size and not 0 < shift_size < window_size:
            raise ValueError(f"shift_size={shift_size} must lie in [0, window_size={window_size}).")
        self.window_size = window_size
        self.shift_size = shift_size
        self.cab_weight = cab_weight
        self.film = adaln_projection(dim, 2)
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TokenAttention(dim, heads)
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, heads)
        )
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)
        self.register_buffer(
            "relative_position_index", relative_position_index(window_size), persistent=False
        )
        self._shift_masks = ShiftedWindowMaskCache()
        self.cab = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1),
            ChannelAttention(dim),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def _attention_bias(self, h: int, w: int, ref: torch.Tensor) -> torch.Tensor:
        """``[windows or 1, heads, N, N]`` additive bias: relative position, plus the shift mask."""
        n = self.window_size**2
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        bias = bias.view(n, n, -1).permute(2, 0, 1).unsqueeze(0)
        if not self.shift_size:
            return bias
        mask = self._shift_masks.get(
            h, w, self.window_size, self.shift_size, device=ref.device, dtype=bias.dtype
        )
        return bias + mask.unsqueeze(1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """``[B, C, H, W]``, ``[B, C]`` -> ``[B, C, H, W]``."""
        b, c, h, w = x.shape
        ws, s = self.window_size, self.shift_size
        shift, scale = self.film(cond).chunk(2, dim=-1)
        y = x * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        conv_branch = self.cab(y)

        nhwc = self.norm1(y.permute(0, 2, 3, 1))
        if s:
            nhwc = torch.roll(nhwc, shifts=(-s, -s), dims=(1, 2))
        tokens = window_partition(nhwc, ws).view(b, -1, ws * ws, c)
        attended = self.attn(tokens, attn_mask=self._attention_bias(h, w, tokens))
        attn_branch = window_reverse(attended.reshape(-1, ws, ws, c), ws, h, w)
        if s:
            attn_branch = torch.roll(attn_branch, shifts=(s, s), dims=(1, 2))

        x = x + attn_branch.permute(0, 3, 1, 2) + self.cab_weight * conv_branch
        flat = x.permute(0, 2, 3, 1).reshape(b, h * w, c)
        flat = flat + self.mlp(self.norm2(flat))
        return flat.view(b, h, w, c).permute(0, 3, 1, 2)


@register_model(
    name="hat",
    training_mode="diffusion",
    spatial_dims=(2,),
    input_domain=("kspace", "image"),
    output_domain=("kspace", "image"),
    accepts_complex=True,
    expects_real_imag_interleaved=True,
)
class HATBackbone(GradCheckpointingMixin, nn.Module, IGenerator):
    """Hybrid Attention Transformer backbone for the k-space cold-diffusion stack."""

    def __init__(
        self,
        in_channels: int = 8,
        out_channels: int = 8,
        dim: int = 96,
        depth: int = 6,
        heads: int = 6,
        window_size: int = 8,
        cab_weight: float = 0.05,
        feature_domain: str = "kspace",
        max_timesteps: float | None = None,
        contrast_emb_dim: int | None = None,
        log_scaled_channels: int = 0,
        geometry_channels: int = 0,
        **kwargs: Any,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.window_size = int(window_size)
        # Both domain views merged on one grid, as in DomainStem. Stride 1 -- HAT's
        # whole argument is full-resolution context.
        self.lift = CrossDomainLift(
            in_channels, feature_domain, geometry_channels, log_scaled_channels
        )
        self.feature_domain = self.lift.feature_domain
        self.shallow = nn.Conv2d(self.lift.out_channels, dim, 3, padding=1)
        self.time = TimeConditioning(dim, max_timesteps=max_timesteps)
        # Built eagerly so the projection is part of the optimizer's parameter
        # set from the start. See
        # ``diffusion_transformer_stem.build_contrast_projection`` for why it
        # is sized this way and left at its default init.
        self.contrast_proj = build_contrast_projection(contrast_emb_dim, dim)
        self.blocks = nn.ModuleList(
            HybridAttentionBlock(
                dim, heads, self.window_size, cab_weight, (i % 2) * (self.window_size // 2)
            )
            for i in range(depth)
        )
        # Not zero-initialised, for the reason DomainHead states: a forward
        # that emits zero is indistinguishable from one that ignores its
        # measurement, and the Tier-2 probe rejects both.
        self.out_conv = nn.Conv2d(dim, out_channels, 3, padding=1)
        stamp_transformer_arch(self)

    def _check_window(self, height: int, width: int) -> None:
        if height % self.window_size or width % self.window_size:
            raise ValueError(
                f"window_size={self.window_size} does not tile a {height}x{width} "
                f"field. Padding to fit would wrap k-space across the window edge, "
                f"so set model_kwargs.window_size to a divisor of both."
            )

    def forward(
        self, x: torch.Tensor, timesteps: torch.Tensor | None = None, **kwargs: Any
    ) -> torch.Tensor:
        self._check_window(x.shape[-2], x.shape[-1])
        h = self.shallow(self.lift(x))

        cond = self.time(
            timesteps,
            x.shape[0],
            x.device,
            max_timesteps=kwargs.get("max_timesteps"),
            scale=kwargs.get("timestep_scale", "unit_interval"),
        )
        cond = apply_contrast_conditioning(
            cond, kwargs.get("contrast_emb"), self.contrast_proj, owner="HATBackbone"
        )

        shallow = h
        ckpt = self._checkpointing_active()
        for block in self.blocks:
            h = checkpoint(block, h, cond, use_reentrant=False) if ckpt else block(h, cond)
        return self.out_conv(h + shallow)

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    @property
    def name(self) -> str:
        return "HAT"

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def generate(self, z: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Generation wrapper to satisfy IGenerator."""
        return self.forward(z, timesteps=kwargs.pop("timesteps", None), **kwargs)
