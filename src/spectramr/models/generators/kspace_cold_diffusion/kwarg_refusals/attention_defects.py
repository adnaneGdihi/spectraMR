"""Attention-kwarg defects of the k-space generator."""

import logging
from collections.abc import Mapping
from typing import Any

from spectramr.models.blocks.attention_plan import (
    AttentionRefusal,
    attention_sites,
)
from spectramr.models.blocks.kspace_attention_registry import (
    attention_kwargs_defects,
)

logger = logging.getLogger(__name__)


def generator_attention_kwargs_defects(backbone_type: str, kw: Mapping[str, Any]) -> list[str]:
    """``kan_dual_domain_kwargs`` defects of a k-space generator's ``model_kwargs``.

    Judged against the block :func:`attention_plan` builds (``none`` for
    ``cross_contrast_olmpa``, which sits at the bottleneck); a refused plan is reported by
    the plan's own refusal, not here.
    """
    declared = kw.get("kan_dual_domain_kwargs")
    if not declared:
        return []
    if not isinstance(declared, Mapping):
        return [f"kan_dual_domain_kwargs must be a mapping, got {type(declared).__name__}."]
    if backbone_type != "complex_unet":
        return [
            f"kan_dual_domain_kwargs is read only by backbone_type: complex_unet "
            f"(got {backbone_type!r}). Remove it."
        ]
    sites = attention_sites(
        backbone_type,
        kw.get("attention_type"),
        force_pure_kspace=bool(kw.get("force_pure_kspace", False)),
        use_complex_conv=bool(kw.get("use_complex_conv")),
    )
    if isinstance(sites, AttentionRefusal):
        return []
    return attention_kwargs_defects(sites[0], declared)
