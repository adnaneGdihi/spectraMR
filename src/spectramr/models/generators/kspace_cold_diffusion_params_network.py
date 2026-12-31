"""Network-seat and bridge knobs of the k-space cold-diffusion generator.

Every field is optional: ``None`` is undeclared, and a constructor keeps its own default.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

__all__ = [
    "BridgeFields",
    "NetworkFields",
]


class NetworkFields(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())

    attention_type: str | None = None

    backbone: Any | None = None
    backbone_type: str | None = None

    block_type: Any | None = None

    condition_with_smaps: bool | None = None

    features: list | None = None

    image_size: Any | None = None

    img_size: Any | None = None

    kan_dc_kwargs: Any | None = None

    kspace_feature_norm: str | None = None

    legacy_rep_fusion: Any | None = None

    network_kspace_units: str | None = None

    network_log_compress: bool | None = None

    network_log_scale: str | None = None

    norm_type: Any | None = None

    num_physical_coils: Any | None = None

    num_repetitions: Any | None = None

    phase_safe_attention_num_heads: Any | None = None

    phase_safe_attention_reduction: Any | None = None

    spade_hidden_channels: Any | None = None

    spade_norm_type: Any | None = None

    time_embedding_dim: int | None = None

    use_complex_conv: bool | None = None

    width: Any | None = None


class BridgeFields(BaseModel):
    model_config = ConfigDict(extra="allow", frozen=True, protected_namespaces=())

    force_pure_kspace: bool | None = None

    im_size: Any | None = None

    kan_dual_domain_kwargs: dict[str, Any] | None = None

    kspace_former_legacy_input_residual: Any | None = None

    kspace_log_scaled: Any | None = None

    num_contrasts: int | None = None

    num_res_blocks: int | None = None

    prior_channel_range: Any | None = None

    reference_channels: int | None = None

    reflect_padding_bottleneck_layers: int | None = None

    target_channels: Any | None = None
