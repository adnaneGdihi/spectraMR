import logging

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from spectramr.models.layers.kan.kan_convs.kans.kan import KAN
from spectramr.models.registry import register_model

logger = logging.getLogger(__name__)


class EnhancedLayerNorm(nn.Module):
    """Enhanced Layer Normalization with configurable strategies for Swin Transformer KAN models.

    Supports:
    - Pre-normalization: LayerNorm → KAN/Attention → Residual
    - Post-normalization: KAN/Attention → LayerNorm → Residual
    - Sandwich normalization: LayerNorm → KAN/Attention → LayerNorm → Residual
    """

    def __init__(self, dim, eps=1e-6, elementwise_affine=True, strategy="pre"):
        super().__init__()
        self.strategy = strategy
        self.eps = eps

        if strategy == "sandwich":
            self.norm_pre = nn.LayerNorm(
                dim,
                eps=eps,
                elementwise_affine=elementwise_affine,
            )
            self.norm_post = nn.LayerNorm(
                dim,
                eps=eps,
                elementwise_affine=elementwise_affine,
            )
        else:
            self.norm = nn.LayerNorm(
                dim,
                eps=eps,
                elementwise_affine=elementwise_affine,
            )

    def forward(self, x, layer_fn=None):
        """Apply layer normalization with the specified strategy.

        Args:
            x: Input tensor
            layer_fn: Layer function (KAN or attention) to apply

        Returns:
            Normalized output"""
        if layer_fn is None:
            # Just apply normalization
            if self.strategy == "sandwich":
                return self.norm_post(self.norm_pre(x))
            return self.norm(x)

        if self.strategy == "pre":
            # Pre-normalization: LayerNorm → Layer → Residual
            return x + layer_fn(self.norm(x))
        if self.strategy == "post":
            # Post-normalization: Layer → LayerNorm → Residual
            return x + self.norm(layer_fn(x))
        if self.strategy == "sandwich":
            # Sandwich: LayerNorm → Layer → LayerNorm → Residual
            normalized = self.norm_pre(x)
            output = layer_fn(normalized)
            return x + self.norm_post(output)
        raise ValueError(f"Unknown normalization strategy: {self.strategy}")


class KANFeedForward(nn.Module):
    """KANFeedForward class."""

    def __init__(
        self,
        dim,
        hidden_dim,
        dropout=0.0,
        use_layer_norm=True,
        layer_norm_eps=1e-6,
    ):
        super().__init__()
        self.use_layer_norm = use_layer_norm

        # The KAN FFN is the registered mechanism of swin_kan_transformer;
        # construction failure must propagate, never degrade to an MLP
        # (pitfall #9/#16).
        if use_layer_norm:
            self.net = nn.Sequential(
                KAN([dim, hidden_dim, dim]),
                nn.LayerNorm(dim, eps=layer_norm_eps),
                nn.Dropout(dropout),
            )
        else:
            self.net = nn.Sequential(
                KAN([dim, hidden_dim, dim]),
                nn.Dropout(dropout),
            )

    def forward(self, x):
        return self.net(x.reshape(-1, x.size(-1))).view(x.shape)


class SimpleWindowAttention(nn.Module):
    """SimpleWindowAttention class."""

    def __init__(self, dim, heads, head_dim, window_size):
        super().__init__()
        inner_dim = head_dim * heads
        self.heads = heads
        self.scale = head_dim**-0.5
        self.window_size = window_size
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim)

    def forward(self, x, mask=None):
        _b, _n, _, h = *x.shape, self.heads
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (rearrange(t, "b n (h d) -> b h n d", h=h) for t in qkv)

        attn_mask = None
        if mask is not None:
            # Additive form keeps the old fully-masked-row behaviour (uniform, not NaN).
            neg = torch.full((), -torch.finfo(q.dtype).max, dtype=q.dtype, device=q.device)
            attn_mask = torch.where(mask.bool(), torch.zeros_like(neg), neg)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class KanSwinBlock(nn.Module):
    """KanSwinBlock class."""

    def __init__(
        self,
        dim,
        heads,
        head_dim,
        mlp_dim,
        shifted,
        window_size,
        dropout=0.1,
        layer_norm_strategy="pre",
        layer_norm_eps=1e-6,
        use_enhanced_layer_norm=True,
        use_layer_norm_kan=True,
    ):
        super().__init__()
        self.dim = dim
        self.use_enhanced_layer_norm = use_enhanced_layer_norm

        # Windowed attention is the mechanism; construction failure must
        # propagate, never degrade to a single nn.Linear (pitfall #9/#16).
        heads = min(heads, 8)  # Limit to maximum 8 heads
        self.attention = SimpleWindowAttention(
            dim,
            heads,
            dim // heads,
            window_size,
        )
        self.use_windowed_attention = True

        # Enhanced layer normalization
        if use_enhanced_layer_norm:
            self.norm1 = EnhancedLayerNorm(
                dim,
                eps=layer_norm_eps,
                strategy=layer_norm_strategy,
            )
            self.norm2 = EnhancedLayerNorm(
                dim,
                eps=layer_norm_eps,
                strategy=layer_norm_strategy,
            )
        else:
            self.norm1 = nn.LayerNorm(dim, eps=layer_norm_eps)
            self.norm2 = nn.LayerNorm(dim, eps=layer_norm_eps)

        # Enhanced KAN feedforward
        self.ffn = KANFeedForward(
            dim,
            mlp_dim,
            dropout,
            use_layer_norm=use_layer_norm_kan,
            layer_norm_eps=layer_norm_eps,
        )

        self.shifted = shifted
        self.window_size = window_size
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Store original for fallback
        original_x = x

        # Validate input shape
        if x.dim() != 3:
            logger.debug(f"Warning: Expected 3D input (B, L, C), got {x.shape}")
            if x.dim() == 2:
                x = x.unsqueeze(1)  # Add sequence dimension
            elif x.dim() == 4:
                b, c, _h, _w = x.shape
                x = x.view(b, c, -1).permute(0, 2, 1)  # (B, H*W, C)
            else:
                return original_x

        _, _, C = x.shape

        # Validate and adapt channel dimensions
        if self.dim != C:
            logger.debug(
                f"Warning: Input channel dimension {C} doesn't match expected {self.dim}"
            )
            if self.dim < C:
                x = x[:, :, : self.dim]  # Truncate
            else:
                # Pad with zeros
                padding = self.dim - C
                x = torch.nn.functional.pad(x, (0, padding))
            C = self.dim

        # Attention and FFN errors, OOM included, propagate: skipping either one
        # returns a different network's output (non-negotiable 3).
        x = x + self.dropout(self.attention(self.norm1(x)))
        return x + self.dropout(self.ffn(self.norm2(x)))


@register_model(name="swin_kan_transformer", training_mode="gan")
class SwinKANGAN(nn.Module):
    """SwinKANGAN class."""

    def __init__(
        self,
        *,
        latent_dim,
        dim,
        depths,
        num_heads,
        window_size,
        mlp_dim,
        final_res,
        patch_size=4,
        channels=3,
        dropout=0.1,
        layer_norm_strategy="pre",
        layer_norm_eps=1e-6,
        use_enhanced_layer_norm=True,
        use_layer_norm_kan=True,
    ):
        super().__init__()
        self.z_dim = latent_dim
        self.dim = dim
        self.final_res = final_res
        self.patch_size = patch_size
        # One 2x upsampling between stages, then the pixel shuffle by ``patch_size``.
        scale = patch_size * 2 ** (len(depths) - 1)
        if final_res % scale:
            raise ValueError(f"final_res={final_res} is not a multiple of {scale}")
        self.init_res = final_res // scale

        self.from_noise = nn.Linear(latent_dim, self.init_res * self.init_res * dim)

        self.layers = nn.ModuleList()
        for i, depth in enumerate(depths):
            for _ in range(depth):
                block = KanSwinBlock(
                    dim,
                    num_heads[i],
                    dim // num_heads[i],
                    mlp_dim,
                    (i % 2 == 1),
                    window_size,
                    dropout,
                    layer_norm_strategy=layer_norm_strategy,
                    layer_norm_eps=layer_norm_eps,
                    use_enhanced_layer_norm=use_enhanced_layer_norm,
                    use_layer_norm_kan=use_layer_norm_kan,
                )
                block.H = self.init_res * (2**i)
                block.W = self.init_res * (2**i)
                self.layers.append(block)

            if i < len(depths) - 1:
                self.layers.append(nn.ConvTranspose2d(dim, dim, 4, 2, 1))

        self.to_pixels = nn.Sequential(
            nn.Conv2d(dim, channels * (patch_size**2), 1),
            nn.PixelShuffle(patch_size),
        )

        # Initialize weights properly for transformer components
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights for transformer components."""
        if isinstance(module, nn.Linear):
            # Use truncated normal for linear layers
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.LayerNorm):
            # LayerNorm weights to 1.0, bias to 0
            nn.init.constant_(module.weight, 1.0)
            nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.Conv2d):
            # Use Kaiming normal for conv layers
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.ConvTranspose2d):
            # Use Kaiming normal for transpose conv layers
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm2d):
            # BatchNorm weights to 1.0, bias to 0
            nn.init.constant_(module.weight, 1.0)
            nn.init.constant_(module.bias, 0)

    def forward(self, z):
        x = self.from_noise(z).view(-1, self.init_res, self.init_res, self.dim).permute(0, 3, 1, 2)
        for layer in self.layers:
            if isinstance(layer, KanSwinBlock):
                x = layer(x.flatten(2).transpose(1, 2)).transpose(1, 2).view_as(x)
            else:
                x = layer(x)
        return self.to_pixels(x)


def get_generator(
    in_channels: int = 1,
    out_channels: int = 1,
    z_dim: int = 256,
    dim: int = 64,
    depths: list[int] | None = None,
    heads: list[int] | None = None,
    window_size: int = 4,
    mlp_dim: int = 256,
    final_res: int = 128,
    patch_size: int = 4,
    layer_norm_strategy: str = "pre",
    layer_norm_eps: float = 1e-6,
    use_enhanced_layer_norm: bool = True,
    use_layer_norm_kan: bool = True,
    **kwargs,
):
    if depths is None:
        depths = [1, 1, 1, 1]
    if heads is None:
        heads = [2, 4, 8, 16]

    return SwinKANGAN(
        latent_dim=z_dim,
        dim=dim,  # Reduced from 192 to 64 for memory efficiency
        depths=depths,  # Reduced from [2, 2, 6, 2] to [1, 1, 1, 1]
        num_heads=heads,  # Reduced from [6, 12, 24, 48] to [2, 4, 8, 16]
        window_size=window_size,  # Reduced from 8 to 4
        mlp_dim=mlp_dim,  # Reduced from 768 to 256
        final_res=final_res,  # Reduced from 256 to 128
        patch_size=patch_size,
        channels=out_channels,
        layer_norm_strategy=layer_norm_strategy,
        layer_norm_eps=layer_norm_eps,
        use_enhanced_layer_norm=use_enhanced_layer_norm,
        use_layer_norm_kan=use_layer_norm_kan,
    )


def get_discriminator(in_channels=1):
    """Get simple discriminator for Swin-KAN to balance the generator/discriminator ratio.
    Target: ~5-10M parameters (down from current 44.7M)
    """
    from ..discriminator_variants import SimpleDiscriminator

    logger.debug("Using SimpleDiscriminator for swin_transformer_kan model (target: 5-10M params)")
    return SimpleDiscriminator(in_channels)
