"""ReconFormer: Recurrent Pyramid Transformer for MRI.

Based on Cluster.md Section 4.2.
Concept: Apply Vision Transformer layers directly to k-space or image patches.
Here we implement a Swin-based block adaptable for k-space processing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from jaxtyping import Float
from torch import Tensor

from spectramr.models.blocks.swin_windows import ShiftedWindowMaskCache
from spectramr.models.registry import register_model


class ReconSwinBlock(nn.Module):
    """Swin Transformer Block with Windowed Self-Attention.

    Implements window-based multi-head self-attention (W-MSA), and its shifted form
    (SW-MSA) when ``shift_size > 0``, as described in "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows".
    """

    def __init__(self, dim, num_heads, window_size=7, mlp_ratio=4.0, shift_size=0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(dim)
        self._shift_masks = ShiftedWindowMaskCache()
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        """Windowed self-attention and MLP on a ``[B, H, W, D]`` map."""
        _, H, W, _ = x.shape
        ws = self.window_size
        # One window covers the whole map: shifting would only mask it into pieces.
        shift = self.shift_size if min(H, W) > ws else 0

        shortcut = x
        x = F.pad(self.norm1(x), (0, 0, 0, -W % ws, 0, -H % ws))
        rows, cols = x.shape[1:3]
        mask = None
        if shift:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))
            mask = self._shift_masks.get(rows, cols, ws, shift, device=x.device) != 0
            mask = mask.repeat(x.shape[0], 1, 1).repeat_interleave(self.num_heads, dim=0)

        windows = self._window_partition(x, ws)
        windows, _ = self.attn(windows, windows, windows, attn_mask=mask, need_weights=False)
        x = self._window_reverse(windows, ws, rows, cols)
        if shift:
            x = torch.roll(x, shifts=(shift, shift), dims=(1, 2))

        x = shortcut + x[:, :H, :W, :]
        return x + self.mlp(self.norm2(x))

    def _window_partition(self, x: Tensor, window_size: int) -> Tensor:
        """Partition a window-divisible map into non-overlapping windows."""
        B, H, W, C = x.shape
        # Reshape: [B, H//ws, ws, W//ws, ws, C] -> [B*nW, ws*ws, C]
        x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
        windows = windows.view(-1, window_size * window_size, C)
        return windows

    def _window_reverse(self, windows: Tensor, window_size: int, H: int, W: int) -> Tensor:
        """Merge windows back to a window-divisible feature map."""
        C = windows.shape[-1]
        x = windows.view(-1, H // window_size, W // window_size, window_size, window_size, C)
        return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, H, W, C)


@register_model(name="recon_former", training_mode="reconstruction")
class ReconFormer(nn.Module):
    """K-Space / Image Domain Transformer for Reconstruction."""

    def __init__(
        self,
        in_channels: int = 2,  # Complex (Real, Imag)
        embedding_dim: int = 96,
        depths: tuple[int, ...] = (2, 2, 6, 2),
        num_heads: tuple[int, ...] = (3, 6, 12, 24),
        window_size: int = 7,
    ):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, embedding_dim, kernel_size=4, stride=4)

        self.layers = nn.ModuleList()
        for i_layer in range(len(depths)):
            layer = nn.Sequential(
                *[
                    # Every second block shifts its windows, so information crosses their borders.
                    ReconSwinBlock(
                        embedding_dim * (2**i_layer),
                        num_heads[i_layer],
                        window_size,
                        shift_size=window_size // 2 if i_block % 2 else 0,
                    )
                    for i_block in range(depths[i_layer])
                ]
            )
            self.layers.append(layer)
            if i_layer < len(depths) - 1:
                # Downsample
                # Simplified merging # IMPL
                self.layers.append(
                    nn.Conv2d(
                        embedding_dim * (2**i_layer),
                        embedding_dim * (2 ** (i_layer + 1)),
                        kernel_size=2,
                        stride=2,
                    )
                )

        # Refinement / Reconstruction Head
        # Output same resolution as input?
        # Typically U-Net shape is needed for recon.
        # This implementation is just the Encoder part + simple upscale for demo.

        last_dim = embedding_dim * (2 ** (len(depths) - 1))
        self.final_upscale = nn.Sequential(
            nn.ConvTranspose2d(last_dim, in_channels, kernel_size=32, stride=32),
            # 4 * 2^(3) = 32 stride total?
            # 4 (patch) * 2 * 2 * 2 = 32.
        )

    def forward(self, x: Float[Tensor, "B C H W"]) -> Float[Tensor, "B C H W"]:
        """
        Args:
            x: Input image or k-space (B, 2, H, W)
        """
        # The network downsamples by 32, so pad up to that multiple and crop the output back.
        height, width = x.shape[-2:]
        x = self.patch_embed(F.pad(x, (0, -width % 32, 0, -height % 32)))

        for layer in self.layers:
            if isinstance(layer, nn.Sequential):
                x = layer(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            else:
                x = layer(x)

        return self.final_upscale(x)[..., :height, :width]
