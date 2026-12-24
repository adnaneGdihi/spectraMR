"""Domain-aware stem, head and time conditioning for the diffusion transformers.

DiT, U-ViT, HAT and DiffiT were published on natural images: one tensor, one
domain, a patch is a picture. MRI arrives k-space-native, and a patch of k-space
is a frequency band whose neighbours share no spatial locality at all -- so a
stem that patch-embeds whichever tensor it was handed silently means two
different things depending on ``force_pure_kspace``.

This module is the one owner of that difference for all four backbones. The stem
embeds **both** views of the field: the other view is filtered where it is local
and transformed back onto the input's grid before the patch embedding
(:class:`~spectramr.models.generators.diffusion_transformer_views.CrossDomainLift`),
so token ``(i, j)`` holds one location, not a k-space band summed with an
unrelated image region. ``feature_domain`` selects which view needs the transform
rather than being recorded and ignored (pitfall 15), and the head returns the
prediction in the domain the caller passed in.

The transformer trunks that consume these tokens are the published architectures;
only the stem and head are the k-space adaptation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.blocks.contrast_conditioning import require_contrast_rows
from spectramr.models.blocks.timestep_embedding import sinusoidal_timestep_embedding
from spectramr.models.generators.diffusion_transformer_views import CrossDomainLift
from spectramr.models.generators.token_geometry import TokenGeometry, token_geometry_record
from spectramr.models.generators.token_stem_modules import (
    CircularTail,
    OverlapPatchEmbed,
    crop_nyquist,
    pad_nyquist,
)
from spectramr.models.initialization import mark_init_protected


class TokenAttention(nn.Module):
    """Multi-head self-attention over ``[*batch, N, D]`` tokens via SDPA.

    Extra leading dims (HAT's ``[B, windows, N, D]``) let a per-window mask
    broadcast over the batch instead of being copied once per sample.
    """

    def __init__(self, dim: int, heads: int):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim={dim} must divide evenly into heads={heads}.")
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        *lead, n, d = x.shape
        qkv = self.qkv(x).reshape(*lead, n, 3, self.heads, d // self.heads)
        q, k, v = qkv.movedim(-3, 0).transpose(-3, -2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.proj(out.transpose(-3, -2).reshape(*lead, n, d))


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """adaLN modulation ``x * (1 + scale) + shift`` over ``[B, N, D]`` tokens.

    ``1 + scale`` rather than ``scale`` so a zero-initialised projection is the
    identity, which is what makes adaLN-Zero start as a no-op.
    """
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def adaln_projection(dim: int, chunks: int) -> nn.Sequential:
    """``SiLU -> Linear(dim, chunks * dim)``, zero-initialised, as DiT's adaLN-Zero.

    The SiLU is what makes the modulation a nonlinear function of the conditioning;
    the conditioning MLP ends in a ``Linear``, and two linears compose into one.
    """
    proj = nn.Linear(dim, chunks * dim)
    nn.init.zeros_(proj.weight)
    nn.init.zeros_(proj.bias)
    mark_init_protected(proj, "adaLN-Zero modulation")
    return nn.Sequential(nn.SiLU(), proj)


class TimeConditioning(nn.Module):
    """Scalar timestep -> ``[B, D]`` conditioning vector.

    ``max_timesteps`` can arrive twice: once at construction (what
    ``backbone_builders.py`` supplies) and once per forward call (what
    ``kspace_cold_diffusion_generator.py`` knows once it has computed its own
    diffusion horizon, which is after every backbone here is already built --
    so the constructor argument is structurally ``None`` on the production
    path). ``forward`` reconciles the two per call rather than mutating
    ``self.max_timesteps``, so the embedding never depends on a prior call's
    kwargs the way a stored override would.
    """

    def __init__(self, dim: int, max_timesteps: float | None = None):
        super().__init__()
        self.dim = dim
        self.max_timesteps = max_timesteps
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(
        self,
        timesteps: torch.Tensor | None,
        batch: int,
        device: torch.device,
        max_timesteps: float | None = None,
        scale: str = "unit_interval",
    ) -> torch.Tensor:
        """Embed ``timesteps``; ``None`` raises, since step 0 would be a silent guess.

        ``scale="integer"`` embeds the step index and ignores both horizons.
        """
        if timesteps is None:
            raise ValueError(
                "TimeConditioning received no timesteps; pass one per sample or a single "
                "broadcast step."
            )
        t = timesteps.float().flatten()
        if t.numel() == 1 and batch > 1:
            t = t.expand(batch)
        # Slicing a longer vector conditions each sample on another sample's step
        # and still trains, so only a broadcast scalar is legal (#2438).
        if t.shape[0] != batch:
            raise ValueError(
                f"TimeConditioning received {t.shape[0]} timesteps for a batch of "
                f"{batch}; pass one per sample or a single broadcast step."
            )
        effective_max = self.max_timesteps
        if max_timesteps is not None:
            if effective_max is not None and float(effective_max) != float(max_timesteps):
                raise ValueError(
                    f"TimeConditioning received max_timesteps={max_timesteps!r} at "
                    f"forward time but was constructed with {effective_max!r}; the "
                    "two owners of the diffusion horizon disagree."
                )
            if effective_max is None:
                effective_max = float(max_timesteps)
        basis = sinusoidal_timestep_embedding(
            t, self.dim, max_timesteps=effective_max, scale=scale
        )
        return self.mlp(basis)


def build_contrast_projection(contrast_emb_dim: int | None, dim: int) -> nn.Linear | None:
    """Size a projection from the generator's contrast width onto this backbone's ``dim``.

    ``kspace_cold_diffusion_generator.py`` builds ``contrast_emb`` at
    ``time_embedding_dim`` (256 by default), never at a backbone's own token
    width, so an exact-width check silently drops the declared FiLM
    conditioning on every arm that widens the trunk. Returns ``None`` when the
    two already agree, so :func:`apply_contrast_conditioning` adds directly
    instead of routing through an identity-shaped ``Linear``. Left at its
    default (non-zero) init deliberately: every caller already gates its own
    conditioning pathway at init (adaLN-Zero, or an explicitly zero-initialised
    FiLM), so a zero-init projection on top would compose two zeros into the
    same saddle issue #471 found in the attention blocks.
    """
    return (
        nn.Linear(int(contrast_emb_dim), dim)
        if contrast_emb_dim is not None and int(contrast_emb_dim) != dim
        else None
    )


def apply_contrast_conditioning(
    cond: torch.Tensor,
    contrast: torch.Tensor | None,
    contrast_proj: nn.Linear | None,
    *,
    owner: str,
) -> torch.Tensor:
    """Reconcile a contrast embedding onto ``cond``, or raise naming both widths.

    An exact width adds directly; a width ``contrast_proj`` was built for gets
    projected first; anything else is unreconcilable and raises rather than
    silently dropping the arm's declared FiLM conditioning (pitfall 9).
    """
    if contrast is None:
        return cond
    require_contrast_rows(contrast, cond.shape[0], owner=owner)
    if contrast.shape[-1] == cond.shape[-1]:
        return cond + contrast
    if contrast_proj is not None and contrast_proj.in_features == contrast.shape[-1]:
        return cond + contrast_proj(contrast)
    raise ValueError(
        f"{owner} received contrast_emb width {contrast.shape[-1]} that matches "
        f"neither cond width {cond.shape[-1]} nor the built contrast_proj "
        f"({contrast_proj.in_features if contrast_proj is not None else 'absent'}). "
        "Set model_kwargs.contrast_emb_dim (or time_embedding_dim) to match the "
        "arm's contrast embedding so the declared FiLM conditioning is not "
        "silently dropped."
    )


class DomainStem(nn.Module):
    """Patch-embed both domain views of an interleaved field, merged on one grid, into tokens.

    ``geometry_channels`` trailing channels are the generator's k-space geometry
    planes; they pass through the lift untransformed. ``geometry``: see :mod:`token_geometry`.
    """

    def __init__(
        self,
        in_channels: int,
        dim: int,
        patch_size: int,
        feature_domain: str,
        log_scaled_channels: int = 0,
        geometry_channels: int = 0,
        geometry: TokenGeometry | None = None,
    ):
        super().__init__()
        self.geometry = geometry or TokenGeometry()
        self.lift = CrossDomainLift(
            in_channels, feature_domain, geometry_channels, log_scaled_channels
        )
        self.feature_domain = self.lift.feature_domain
        self.patch_size = int(patch_size)
        self.dim = int(dim)
        c, p = self.lift.out_channels, self.patch_size
        overlap = self.geometry.stem == "overlap"
        self.proj = OverlapPatchEmbed(c, dim, p) if overlap else nn.Conv2d(c, dim, p, stride=p)

    def grid(self, height: int, width: int) -> tuple[int, int]:
        """Token grid for a field of this size, or raise if it does not tile.

        Cropping or padding to fit would change the field of view of every arm
        that happens to pick a non-dividing size, and in k-space a crop discards
        the highest frequencies outright (pitfall 9). The odd grid drops Nyquist first.
        """
        height, width = height - self.geometry.odd, width - self.geometry.odd
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"patch_size={self.patch_size} does not tile a {height}x{width} field. "
                f"Set model_kwargs.patch_size to a divisor of both."
            )
        return height // self.patch_size, width // self.patch_size

    def token_geometry_record(self) -> dict[str, object]:
        """What this stem built, for the ``model_token_geometry`` provenance scan."""
        return token_geometry_record(self.geometry, self.patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``[B, 2C, H, W]`` -> ``[B, N, D]`` tokens."""
        self.grid(x.shape[-2], x.shape[-1])
        h = self.lift(x)
        if self.geometry.odd:  # after the lift, so its FFTs see the full N
            h = crop_nyquist(h)
        return self.proj(h).flatten(2).transpose(1, 2)


class DomainHead(nn.Module):
    """Project tokens back to an interleaved field in the stem's input domain.

    The adaLN modulation (:func:`adaln_projection`) is zero-initialised, so the head starts as a plain
    ``LayerNorm -> Linear``; the projection deliberately is NOT. DiT zero-inits
    its final layer so the whole model emits zero at step 0, and that is exactly
    the measurement-independent output this framework's Tier-2 probe rejects --
    a forward whose result does not move when its input does is the DC-blob
    facade class, and the probe cannot tell "untrained" from "ignores its
    measurement". The property the paper credits for stability lives in the
    blocks' adaLN-Zero gates, which are kept.
    """

    def __init__(
        self, dim: int, out_channels: int, patch_size: int, geometry: TokenGeometry | None = None
    ):
        super().__init__()
        self.patch_size = int(patch_size)
        self.out_channels = int(out_channels)
        self.geometry = geometry or TokenGeometry()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.modulation = adaln_projection(dim, 2)
        self.proj = nn.Linear(dim, patch_size * patch_size * out_channels)
        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)
        mark_init_protected(self.proj, "output head: small, not zero")
        if self.geometry.tail == "circular3x3":
            self.tail = CircularTail(self.out_channels)

    def forward(
        self, tokens: torch.Tensor, cond: torch.Tensor, grid: tuple[int, int]
    ) -> torch.Tensor:
        """``[B, N, D]`` -> ``[B, out_channels, H, W]``."""
        shift, scale = self.modulation(cond).chunk(2, dim=-1)
        h = self.proj(modulate(self.norm(tokens), shift, scale))
        gh, gw = grid
        p, c = self.patch_size, self.out_channels
        h = h.reshape(h.shape[0], gh, gw, p, p, c)
        h = h.permute(0, 5, 1, 3, 2, 4).reshape(h.shape[0], c, gh * p, gw * p)
        return self.tail(h) if self.geometry.tail == "circular3x3" else h

    def restore(self, field: torch.Tensor) -> torch.Tensor:
        """Re-insert the Nyquist row and column the odd grid dropped, as zeros."""
        return pad_nyquist(field) if self.geometry.odd else field
