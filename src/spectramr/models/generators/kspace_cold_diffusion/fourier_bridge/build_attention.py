"""``FourierBridgeNetwork.__init__`` stage: the attention record."""

import logging

from spectramr.models.blocks.attention import (
    PhaseSafeDualAttention,
)
from spectramr.models.blocks.attention_plan import (
    AttentionRefusal,
    attention_plan,
)

logger = logging.getLogger(__name__)


def build_attention(
    self, config, backbone_type, force_pure_kspace, planned_attention, backbone_kwargs
):

    # Bridge-level phase-safe attention refines the backbone output with an image-domain
    # query. Every attention arm gets it, so attention arms differ only in their block;
    # it needs two or more complex coils, so narrower outputs never build it.
    plan = planned_attention or attention_plan(
        backbone_type,
        backbone_kwargs.get("attention_type"),
        force_pure_kspace=force_pure_kspace,
        use_complex_conv=bool(backbone_kwargs.get("use_complex_conv")),
        out_channels=config.out_channels,
    )
    if isinstance(plan, AttentionRefusal):
        raise ValueError(plan.reason)
    self.phase_safe_attention_record = {
        "attention_type": plan.attention,
        "source": plan.source,
        "built": plan.bridge,
        "reason": plan.bridge_reason,
    }
    if self.phase_safe_attention_record["built"]:
        # Phase 5: Get optional attention config from model_kwargs
        # For complex k-space with in_channels=2 (real, imag),
        # PhaseSafeDualAttention expects in_channels=1 (one complex channel)
        num_heads = backbone_kwargs.get("phase_safe_attention_num_heads", 1)
        reduction = backbone_kwargs.get("phase_safe_attention_reduction", 1)
        # in_channels should be config.out_channels // 2 for complex data (1 complex = 2 real)
        attention_in_channels = max(1, config.out_channels // 2)
        self.phase_safe_attention = PhaseSafeDualAttention(
            in_channels=attention_in_channels,
            num_heads=num_heads,
            reduction=reduction,
        )
    else:
        self.phase_safe_attention = None
