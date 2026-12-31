"""v6.1 model registrations — aliases + lightweight wrappers.

Plan: TODO/backlog_paradigm_expansion_roadmap.md (PR-3..PR-25),
      TODO/integration_plan_ulf_cheap_fast_mri.md (ideas 1, 2, 5, 8, 10),
      TODO/backlog_baseline_replication_experiment_11.md,
      TODO/backlog_multi_contrast_remaining.md.

All v6.1 ``model_type`` strings referenced by the new experiment YAMLs
land here. Most are thin wrappers (forward-pass passthroughs) over
already-registered backbones; the strategy classes carry the actual
training-loop logic. The wrappers:

- expose ``model_type`` to the audit and registry
- annotate the right capabilities so the audit ladder reports the
  correct domain / spatial dims
- forward to a configurable backbone (``unet`` by default) so the YAML
  smoke test does not need any new architecture code

When someone needs a *real* learned mask (LOUPE) or trajectory (PILOT)
or vendor embedding etc., they implement it inside the wrapper and
the registration line stays the same.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch
import torch.nn as nn

from spectramr.config.schemas.child_node import ChildNode, child_node
from spectramr.models.child_slots import ChildSlot
from spectramr.models.construction.child_builder import build_child
from spectramr.models.forwarded_signature import reports_backbone_signature
from spectramr.models.registry import register_model

_DEFAULT_BACKBONE = ChildNode(type="configurable_unet")


# ============================================================
# Generic v6.1 wrapper — used by most "thin pass-through" models
# ============================================================


class _BackboneAlias(nn.Module):
    """Generic forwarding wrapper. Strategy classes do the real work.

    The backbone is a ``{type, params}`` node built by ``build_child``: an unknown type or an
    undeclared param raises (CLAUDE.md #3) instead of degrading to a default. The forward
    path raises on signature errors so feature flags such as ``hypernet_modulation`` aren't
    silently dropped. See TODO/audit/09_models_registry_generators.md §3.5.
    """

    child_slots: ClassVar[Mapping[str, ChildSlot]] = {
        "backbone": ChildSlot(forced=frozenset({"in_channels", "out_channels", "spatial_dims"})),
    }

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        spatial_dims: int = 2,
        backbone: ChildNode | Mapping[str, Any] = _DEFAULT_BACKBONE,
    ) -> None:
        super().__init__()
        self.backbone = build_child(
            type(self),
            "backbone",
            backbone,
            forced={
                "in_channels": in_channels,
                "out_channels": out_channels,
                "spatial_dims": spatial_dims,
            },
        )

    @reports_backbone_signature
    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        # Fail loud on signature mismatch instead of silently dropping
        # *args/**kwargs (which masks contrast-conditioning, time-step
        # injection, and other feature flags).
        return self.backbone(x, *args, **kwargs)


# ============================================================
# Learnable / active acquisition (PR-11 / PR-25)
# ============================================================


@register_model(
    name="loupe",
    training_mode="learnable_acquisition",
    spatial_dims=(2,),
    # The backbone sees the pre_model image the strategy undersamples, not k-space.
    input_domain="image",
    output_domain="image",
    accepts_complex=True,
    requires_paired_data=True,
)
class LOUPEModel(_BackboneAlias):
    """LOUPE wrapper — strategy injects the learnable mask layer."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        spatial_dims: int = 2,
        backbone: ChildNode | Mapping[str, Any] = _DEFAULT_BACKBONE,
        share_across_coils: bool | None = None,
    ) -> None:
        del share_across_coils  # the strategy reads and validates it from model_kwargs
        super().__init__(in_channels, out_channels, spatial_dims, backbone)


@register_model(
    name="pilot",
    training_mode="learnable_acquisition",
    spatial_dims=(2,),
    # The backbone sees the pre_model image the strategy undersamples, not k-space.
    input_domain="image",
    output_domain="image",
    accepts_complex=True,
    requires_paired_data=True,
)
class PILOTModel(_BackboneAlias):
    """PILOT wrapper — strategy injects the learnable trajectory."""

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        spatial_dims: int = 2,
        backbone: ChildNode | Mapping[str, Any] = _DEFAULT_BACKBONE,
        num_shots: int | None = None,
        samples_per_shot: int | None = None,
    ) -> None:
        del num_shots, samples_per_shot  # the strategy reads and validates them from model_kwargs
        super().__init__(in_channels, out_channels, spatial_dims, backbone)


@register_model(
    name="bald_active_recon",
    training_mode="active_acquisition",
    spatial_dims=(2,),
    input_domain="kspace",
    output_domain="image",
    requires_paired_data=True,
)
class BALDActiveReconModel(_BackboneAlias):
    """BALD wrapper: MC dropout on the backbone's feature maps; the strategy drives the loop.

    ``mc_dropout_p`` adds channel dropout to the output of every parametrised backbone
    stage except the last (the output head), active in train mode and while
    ``mc_active`` is set (Gal & Ghahramani 2016), so posterior sampling can run in eval
    mode without touching normalisation statistics. Without it the samples BALD
    compares are identical and every line scores zero.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        spatial_dims: int = 2,
        backbone: ChildNode | Mapping[str, Any] = _DEFAULT_BACKBONE,
        mc_dropout_p: float = 0.0,
        num_posterior_samples: int | None = None,
    ) -> None:
        del num_posterior_samples  # the strategy reads and validates it from model_kwargs
        super().__init__(in_channels, out_channels, spatial_dims, backbone)
        if not 0.0 <= float(mc_dropout_p) < 1.0:
            raise ValueError(f"mc_dropout_p must lie in [0, 1), got {mc_dropout_p}")
        self.mc_dropout_p = float(mc_dropout_p)
        self.mc_active = False
        self.mc_dropout_stages: list[str] = []
        if self.mc_dropout_p == 0.0:
            return
        stages = [
            (n, m)
            for n, m in self.backbone.named_children()
            if next(m.parameters(), None) is not None
        ]
        for name, module in stages[:-1]:
            module.register_forward_hook(self._feature_dropout)
            self.mc_dropout_stages.append(name)
        if not self.mc_dropout_stages:
            kind = child_node(backbone, path="backbone").type
            raise ValueError(f"backbone {kind!r} has no stage before its head to drop out")

    def _feature_dropout(self, _module: nn.Module, _inputs: Any, output: Any) -> Any:
        if not isinstance(output, torch.Tensor) or output.dim() < 3:
            return output
        drop = nn.functional.dropout2d if output.dim() == 4 else nn.functional.dropout
        return drop(output, self.mc_dropout_p, self.training or self.mc_active)


# ============================================================
# Multi-contrast wrappers (Items 1-4)
# ============================================================


# contrast_agnostic_encoder lives in models/generators/contrast_agnostic_encoder.py.


# frozen_backbone_with_head lives in models/generators/frozen_backbone_with_head.py.


# NOTE (audit 2026-05-28): latent_diffusion_residual_head is NOT stubbed here.
# The real implementation lives in
# spectramr/models/generators/latent_diffusion_with_residual_head.py
# (LatentDiffusionWithResidualHead) and registers the same name; it is
# auto-imported via the `spectramr.models.generators` walk, which runs before
# this module. Keeping the old _BackboneAlias placeholder double-registered the
# name and tripped the fail-loud collision guard — and because that guard
# RAISES, it aborted the import of this entire module, silently dropping every
# registration below it (latent_diffusion_multi_axis_cfg, vendor_aware_translation,
# multi_param_mapping, cross_field_fm, ...). Same fix as the cdiffmr/shen2024/fdb
# baselines noted further down.


# latent_diffusion_multi_axis_cfg lives in models/generators/latent_diffusion_multi_axis_cfg.py.


# vendor_aware_translation lives in models/generators/vendor_aware_translation.py.


# cdiffmr_baseline / shen2024_baseline / fdb_baseline are registered by the out-of-tree
# ``spectramr_baselines`` plugin; a placeholder here would trip the duplicate guard.


# ============================================================
# Multi-parameter mapping + cross-field FM (ideas 2, 5, 10)
# ============================================================


# multi_param_mapping lives in models/generators/multi_param_mapping.py.


# cross_field_fm lives in models/generators/cross_field_fm.py.


@register_model(
    name="scas",
    training_mode="learnable_acquisition",
    spatial_dims=(2,),
    input_domain="kspace",
    output_domain="image",
)
class SCASModel(_BackboneAlias):
    """Alias for the scout-conditioned adaptive sampler."""


@register_model(
    name="diffusion",
    training_mode="diffusion",
    spatial_dims=(2,),
    input_domain="image",
    output_domain="image",
)
class GenericDiffusion(_BackboneAlias):
    """Generic diffusion alias for EDM and similar variants."""

    @property
    def consumes_time(self) -> bool:
        """Whether a noise level changes the output, as the backbone declares it."""
        return bool(getattr(self.backbone, "consumes_time", True))


__all__ = [
    "BALDActiveReconModel",
    "GenericDiffusion",
    "LOUPEModel",
    "PILOTModel",
    "SCASModel",
]
