"""Knob resolution of ``MultiContrastContrastiveStrategy``, split out of it."""

from __future__ import annotations

from typing import Any

__all__ = ["resolve_mc_knobs"]


def resolve_mc_knobs(config: Any) -> dict[str, Any]:
    """Resolve + validate ``config.training.ssl.multi_contrast_contrastive``; no defaults.

    ``training.ssl`` arrives as a dict at runtime, so the block is coerced through
    ``MultiContrastContrastiveConfigSchema`` for its field validation.

    Raises:
        ValueError: the block is absent, ``temperature`` is not positive, or
            ``symmetrize`` and ``use_momentum`` are both on (the second InfoNCE
            direction through a gradient-frozen momentum target is a no-op).
    """
    from spectramr.config.schemas.base import (
        MultiContrastContrastiveConfigSchema,
    )

    # ``ssl`` exists only on the SSL training schema variant.
    ssl_cfg = getattr(config.training, "ssl", None)
    if isinstance(ssl_cfg, dict):
        raw = ssl_cfg.get("multi_contrast_contrastive")
    else:
        raw = getattr(ssl_cfg, "multi_contrast_contrastive", None) if ssl_cfg else None
    if raw is None:
        raise ValueError(
            "MultiContrastContrastiveStrategy requires the nested block "
            "config.training.ssl.multi_contrast_contrastive "
            "(temperature/symmetrize/use_momentum/momentum/warmup_steps). "
            "It is absent — refusing to fall back to defaults that would "
            "silently ignore the YAML."
        )
    if isinstance(raw, MultiContrastContrastiveConfigSchema):
        mc_cfg = raw
    else:
        mc_cfg = MultiContrastContrastiveConfigSchema.model_validate(raw)
    temperature = float(mc_cfg.temperature)
    if temperature <= 0:
        raise ValueError(f"multi_contrast_contrastive.temperature must be > 0, got {temperature}")
    symmetrize = bool(mc_cfg.symmetrize)
    use_momentum = bool(mc_cfg.use_momentum)
    if symmetrize and use_momentum:
        raise ValueError(
            "multi_contrast_contrastive: symmetrize=True is incompatible "
            "with use_momentum=True — the momentum target encoder is "
            "gradient-frozen, so the second InfoNCE direction has no "
            "gradient path and symmetrize would silently no-op. Set "
            "either symmetrize=False or use_momentum=False."
        )
    return {
        "temperature": temperature,
        "symmetrize": symmetrize,
        "use_momentum": use_momentum,
        "momentum": float(mc_cfg.momentum),
        "warmup_steps": int(mc_cfg.warmup_steps),
    }
