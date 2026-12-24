"""Which arms the checkpoint-op scoring forward ``forward(x)`` refuses, and why."""

from __future__ import annotations

from typing import Any

from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.domain.exceptions import ConfigurationError


def refuse_unscorable(settings: Any, family: str) -> str:
    """``family`` when the scoring forward can serve the arm; raise before any strategy is built.

    Raises:
        ConfigurationError: A cold-diffusion arm with k-space normalization, or any arm of
            the diffusion family.
    """
    if family == "cold_diffusion" and NormalizationPlan.from_config(settings).kspace.enabled:
        raise ConfigurationError(
            "The checkpoint-op scoring forward cannot serve a cold-diffusion arm that declares "
            "data.processing k-space normalization: it calls forward(x) with the loader-"
            "normalized input but without the loader's kspace_scale, which the strategy needs "
            "to invert its output, and the operation scores against loader-normalized targets. "
            "Score this arm through validation."
        )
    if family == "diffusion":
        raise ConfigurationError(
            "The checkpoint-op scoring forward cannot serve a diffusion-family arm: it calls "
            "forward(x) with no conditioning kwargs, so the sampler would run unconditioned "
            "from x instead of the chain training validates with. Score this arm through "
            "validation."
        )
    return family


__all__ = ["refuse_unscorable"]
