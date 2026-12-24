"""Generator-level kwarg refusals."""

import logging
from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.child_node import (
    DEFAULT_BACKBONE_TYPE,
    child_type,
)
from spectramr.models.blocks.attention_plan import (
    AttentionRefusal,
    attention_plan,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.backbone_refusals import (
    backbone_kwargs_refusals,
)
from spectramr.models.generators.kspace_cold_diffusion.kwarg_refusals.branch_knobs import (
    KwargRefusal,
)

logger = logging.getLogger(__name__)


def backbone_kwargs_defects(model_kwargs: Mapping[str, Any] | None) -> list[str]:
    """The messages of :func:`backbone_kwargs_refusals`, in order; the constructor raises the first."""
    return [r.message for r in backbone_kwargs_refusals(model_kwargs)]


def attention_plan_args(kwargs: Mapping[str, Any], out_channels: int | None) -> dict[str, Any]:
    """The arguments :func:`attention_plan` decides an arm's attention from, read off its kwargs.

    ``kwargs`` are what :func:`resolve_generator_kwargs` builds; ``out_channels`` is the
    ``model.out_channels`` the builder hands the generator.
    """
    return {
        "backbone_type": child_type(kwargs, "backbone", DEFAULT_BACKBONE_TYPE),
        "declared": kwargs.get("attention_type"),
        "force_pure_kspace": bool(kwargs.get("force_pure_kspace", False)),
        "use_complex_conv": bool(kwargs.get("use_complex_conv")),
        "out_channels": out_channels,
    }


def model_kwarg_refusals(
    model_kwargs: Mapping[str, Any] | None, *, out_channels: int | None
) -> list[KwargRefusal]:
    """Every refusal of the resolved kwargs: the backbone rules, then the attention plan's."""
    kw = dict(model_kwargs or {})
    plan = attention_plan(**attention_plan_args(kw, out_channels))
    refused = isinstance(plan, AttentionRefusal)
    return backbone_kwargs_refusals(kw) + (
        [KwargRefusal(("attention_type",), plan.reason)] if refused else []
    )
