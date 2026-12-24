"""Feature-domain SSOT for the ComplexUNet attention dispatch.

The k-space cold-diffusion stack feeds its backbone either **k-space** or
**image** features depending on the YAML knob
``model.model_kwargs.force_pure_kspace`` (``FourierBridgeNetwork`` skips the
entry ``ifft2c`` / exit ``fft2c`` when it is true). Several attention blocks
carry an internal domain assumption (``fft2c``-first vs ``ifft2c``-first), so
the dispatch must tell each block which domain its input tensor actually is.

This module is the single source of truth for:

* the valid ``feature_domain`` values (``validate_feature_domain``),
* the shared interleaved<->complex layout helpers used by the domain-aware
  blocks.

The ``feature_domain`` value is DERIVED (``"kspace" if force_pure_kspace else
"image"``) — it is intentionally not a YAML knob of its own, so there is no
new unread-knob surface (pitfall #15).
"""

from __future__ import annotations

import torch

FEATURE_DOMAINS: frozenset[str] = frozenset({"kspace", "image"})


def validate_feature_domain(value: str) -> str:
    """Normalise and validate a ``feature_domain`` string.

    Raises on anything outside :data:`FEATURE_DOMAINS` — an unknown domain
    must never silently degrade to a default (pitfall #9).
    """
    v = str(value).lower()
    if v not in FEATURE_DOMAINS:
        raise ValueError(
            f"Unknown feature_domain {value!r}. Valid options: {sorted(FEATURE_DOMAINS)}"
        )
    return v


# ---------------------------------------------------------------------------
# Shared layout helpers: interleaved real [B, 2C, H, W] <-> complex [B, C, H, W]
# ---------------------------------------------------------------------------


def interleaved_to_complex(x: torch.Tensor) -> torch.Tensor:
    """``[B, 2C, H, W]`` real interleaved -> ``[B, C, H, W]`` complex."""
    if x.shape[1] % 2 != 0:
        raise ValueError(f"interleaved layout requires even channels, got {x.shape[1]}")
    # One contiguous copy instead of two strided slices (each a zero-fill in backward).
    return torch.view_as_complex(x.unflatten(1, (-1, 2)).movedim(2, -1).contiguous())


def complex_to_interleaved(x: torch.Tensor) -> torch.Tensor:
    """``[B, C, H, W]`` complex -> ``[B, 2C, H, W]`` real interleaved."""
    # contiguous(): for C = 1 the flatten is a strided view that would alias the input.
    return torch.view_as_real(x.resolve_conj()).movedim(-1, 2).flatten(1, 2).contiguous()
