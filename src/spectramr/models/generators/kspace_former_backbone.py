"""KSpaceFormer -- a transformer trunk with a full-resolution path, for k-space fields.

The patch transformers in this package (DiT, DiffiT, U-ViT) route every coefficient through
one token: an 8x8 patch of the lifted field is embedded into ``dim`` numbers and predicted
back from them, with no path at the field's own resolution. On k-space that bottleneck is
the whole model, because neighbouring coefficients are not redundant the way neighbouring
pixels are. Their validation images are blurred, with a patch grid.

This trunk keeps the published token blocks and changes what surrounds them:

* a convolutional stem and head at full resolution, joined by a skip, so the tokens carry
  the long-range part of the prediction and the convolutions the per-coefficient part;
* circular padding, since a DFT grid is periodic in both domains;
* a bias-free un-patchify and head, so no term is added identically to every patch.

A residual on the input field is the generator's ``output_residual: input``, not this trunk's.

Both domain views reach the stem through :class:`CrossDomainLift`, as for the other trunks.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from spectramr.models.blocks.grad_checkpointing import GradCheckpointingMixin
from spectramr.models.generators.diffusion_transformer_stem import (
    TimeConditioning,
    adaln_projection,
    apply_contrast_conditioning,
    build_contrast_projection,
    modulate,
)
from spectramr.models.generators.diffusion_transformer_views import CrossDomainLift
from spectramr.models.generators.dit_backbone import DiTBlock
from spectramr.models.generators.transformer_arch_version import stamp_transformer_arch
from spectramr.models.generators.transformer_positions import LearnedPositions
from spectramr.models.initialization import mark_init_protected
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import register_model


def _circular_conv(in_channels: int, out_channels: int) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode="circular", bias=False)


class TokenUnpatchify(nn.Module):
    """``[B, N, D]`` tokens -> ``[B, C, H, W]`` features, adaLN-modulated and bias-free."""

    def __init__(self, dim: int, channels: int, patch_size: int):
        super().__init__()
        self.patch_size = int(patch_size)
        self.channels = int(channels)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.modulation = adaln_projection(dim, 2)
        self.proj = nn.Linear(dim, self.patch_size**2 * self.channels, bias=False)

    def forward(
        self, tokens: torch.Tensor, cond: torch.Tensor, grid: tuple[int, int]
    ) -> torch.Tensor:
        shift, scale = self.modulation(cond).chunk(2, dim=-1)
        h = self.proj(modulate(self.norm(tokens), shift, scale))
        gh, gw = grid
        p, c = self.patch_size, self.channels
        h = h.reshape(h.shape[0], gh, gw, p, p, c).permute(0, 5, 1, 3, 2, 4)
        return h.reshape(h.shape[0], c, gh * p, gw * p)


@register_model(
    name="kspace_former",
    training_mode="diffusion",
    spatial_dims=(2,),
    input_domain=("kspace", "image"),
    output_domain=("kspace", "image"),
    accepts_complex=True,
    expects_real_imag_interleaved=True,
)
class KSpaceFormerBackbone(GradCheckpointingMixin, nn.Module, IGenerator):
    """Transformer trunk with a full-resolution convolutional path around the tokens."""

    def __init__(
        self,
        in_channels: int = 8,
        out_channels: int = 8,
        image_size: int = 256,
        dim: int = 256,
        depth: int = 8,
        heads: int = 4,
        patch_size: int = 4,
        mlp_ratio: float = 4.0,
        stem_channels: int = 64,
        feature_domain: str = "kspace",
        max_timesteps: float | None = None,
        contrast_emb_dim: int | None = None,
        log_scaled_channels: int = 0,
        geometry_channels: int = 0,
        **kwargs: Any,
    ):
        super().__init__()
        if "input_residual" in kwargs:
            raise ValueError(
                "KSpaceFormerBackbone no longer adds its input: input_residual was removed. "
                "Use the k-space generator's model_kwargs.output_residual: input."
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patch_size = int(patch_size)
        self.lift = CrossDomainLift(
            in_channels, feature_domain, geometry_channels, log_scaled_channels
        )
        self.feature_domain = self.lift.feature_domain
        width = int(stem_channels)
        self.stem = nn.Sequential(
            _circular_conv(self.lift.out_channels, width), nn.GELU(), _circular_conv(width, width)
        )
        self.patchify = nn.Conv2d(width, dim, self.patch_size, stride=self.patch_size)
        reference_grid = max(1, int(image_size) // self.patch_size)
        self.positions = LearnedPositions(dim, reference_grid, self.feature_domain)
        self.time = TimeConditioning(dim, max_timesteps=max_timesteps)
        self.blocks = nn.ModuleList([DiTBlock(dim, heads, mlp_ratio) for _ in range(depth)])
        self.unpatchify = TokenUnpatchify(dim, width, self.patch_size)
        self.fuse = nn.Sequential(_circular_conv(2 * width, width), nn.GELU())
        self.head = _circular_conv(width, out_channels)
        # Small, not zero: a head that emits a constant fails the input-dependence probe.
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        mark_init_protected(self.head, "output head: small, not zero")
        self.contrast_proj = build_contrast_projection(contrast_emb_dim, dim)
        stamp_transformer_arch(self)

    def grid(self, height: int, width: int) -> tuple[int, int]:
        """Token grid for a field of this size, or raise if the patch does not tile it."""
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"patch_size={self.patch_size} does not tile a {height}x{width} field. "
                "Set model_kwargs.patch_size to a divisor of both."
            )
        return height // self.patch_size, width // self.patch_size

    def forward(
        self, x: torch.Tensor, timesteps: torch.Tensor | None = None, **kwargs: Any
    ) -> torch.Tensor:
        grid = self.grid(x.shape[-2], x.shape[-1])
        local = self.stem(self.lift(x))
        tokens = self.patchify(local).flatten(2).transpose(1, 2) + self.positions(grid)

        cond = self.time(
            timesteps,
            x.shape[0],
            x.device,
            max_timesteps=kwargs.get("max_timesteps"),
            scale=kwargs.get("timestep_scale", "unit_interval"),
        )
        cond = apply_contrast_conditioning(
            cond, kwargs.get("contrast_emb"), self.contrast_proj, owner="KSpaceFormerBackbone"
        )

        ckpt = self._checkpointing_active()
        for block in self.blocks:
            tokens = (
                checkpoint(block, tokens, cond, use_reentrant=False)
                if ckpt
                else block(tokens, cond)
            )
        fused = self.fuse(torch.cat([local, self.unpatchify(tokens, cond, grid)], dim=1))
        return self.head(fused)

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape

    @property
    def name(self) -> str:
        return "KSpaceFormer"

    def get_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def generate(self, z: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Generation wrapper to satisfy IGenerator."""
        return self.forward(z, timesteps=kwargs.pop("timesteps", None), **kwargs)
