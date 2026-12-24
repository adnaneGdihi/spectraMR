"""Telemetry and optimiser hooks of the k-space cold-diffusion generator."""

import logging

import torch

from spectramr.infrastructure.physics.data_consistency import (
    NoiseAdaptiveDataConsistency,
)
from spectramr.infrastructure.physics.whitened_guard_dc import WhitenedGuardDataConsistency
from spectramr.infrastructure.physics.wiener_gain_dc import WienerGainDataConsistency
from spectramr.models.generators.attention_gamma_groups import (
    ATTENTION_GAMMA_LR_RATIO_DEFAULT,
    attention_gamma_telemetry,
    parameter_norm_telemetry,
    split_attention_gamma_group,
)
from spectramr.models.generators.kan_param_groups import build_kan_param_groups

logger = logging.getLogger(__name__)


def set_kan_sample_collection(self, enabled: bool) -> None:
    """Toggle input-sample collection on every KAN layer in the generator.

    Used by the diffusion strategy: enable at the start of training,
    disable after the grid-extension warm-up window (default 10K iters).
    While enabled, each KANLayer caches a small ring buffer of its
    recent inputs on CPU so ``update_kan_grids()`` can fit a new grid
    to the empirical distribution.
    """
    from spectramr.models.blocks.kan_layer import KANLayer

    n = 0
    for module in self.modules():
        if isinstance(module, KANLayer):
            module.set_sample_collection(enabled)
            n += 1
    return None if n else None  # noqa: RUF034


def update_kan_grids(self) -> int:
    """Trigger grid extension on every KAN layer using its buffered samples.

    Plan §9 risk #1 mitigation: call this at iter 2K, 4K, 6K, 8K during
    the first 10K iters of training. After that, freeze (call
    ``set_kan_sample_collection(False)``).

    Returns:
        Number of KAN layers whose grid was actually updated. Layers
        with empty buffers (e.g. layers that haven't seen forwards yet)
        are silently skipped.
    """
    from spectramr.models.blocks.kan_layer import KANLayer

    updated = 0
    for module in self.modules():
        if isinstance(module, KANLayer) and module._collected_samples:
            module.update_grid_from_samples()  # uses buffered samples
            updated += 1
    return updated


def get_kan_trust_map_telemetry(self) -> dict[str, torch.Tensor]:
    """Return the most-recent KAN ADC trust-map summary statistics.

    Reports four values: mean trust at the central 8% of k-space (DC
    region), mean trust at the periphery, overall mean, and overall
    std. Center > periphery is the expected pattern for any
    well-conditioned MRI reconstruction (low-frequency measurements
    should be trusted more than noisy high-frequency ones).

    Returns an empty dict if the model is not using KAN ADC.
    """
    from spectramr.infrastructure.physics.kan_data_consistency import (
        KANAdaptiveDataConsistency,
    )

    # Values are 0-d device tensors (cloned, since the buffer is rewritten in
    # place by the next forward); the training loop's fused host transfer is
    # the only sync (#1448).
    if isinstance(self.dc_layer, KANAdaptiveDataConsistency):
        prefix = "kan_trust"
    elif isinstance(self.dc_layer, NoiseAdaptiveDataConsistency):
        # Same [center, periphery, mean, std] trust layout; surfaced so the
        # DC shootout can watch for a blob (center≈1, periphery≈1 with a dark
        # output) vs healthy denoising (center high, periphery low).
        prefix = "noise_adaptive_trust"
    elif isinstance(self.dc_layer, WhitenedGuardDataConsistency):
        return {"whitened_guard/bind_fraction": self.dc_layer._last_bind_fraction.detach().clone()}
    else:
        return {}
    stats = self.dc_layer._last_trust_stats.detach().clone()
    names = ("center", "periphery", "mean", "std")
    out = {f"{prefix}/{name}": stats[i] for i, name in enumerate(names)}
    if isinstance(self.dc_layer, WienerGainDataConsistency):
        out["wiener_gain/alpha"] = self.dc_layer._last_gain.detach().clone()
        gain_stats = self.dc_layer._last_gain_stats.detach().clone()
        for i, name in ((1, "alpha_min"), (2, "alpha_max"), (3, "alpha_bound_frac")):
            out[f"wiener_gain/{name}"] = gain_stats[i]
    return out


def get_kan_gate_telemetry(self) -> dict[str, torch.Tensor]:
    """Aggregate the most-recent KAN gate values across all blocks.

    Each ``KANGatedDualDomainAttention`` instance writes its last batch's
    gate means into a 3-element ``_last_gates`` buffer ``(g_img, g_kspace,
    g_cross)``. This method averages across all blocks in the network and
    returns a flat dict of 0-d device tensors, keyed ``kan_gate/img``,
    ``kan_gate/kspace``, ``kan_gate/cross`` and ``kan_gate/img_active_blocks``
    (the block count). Nothing here syncs; the caller transfers them to the
    host with the rest of its metrics, at its log interval.

    Returns an empty dict if no KAN attention blocks are present.
    """
    from spectramr.models.blocks.dual_domain_attention_kan import (
        KANGatedDualDomainAttention,
    )

    gates = [
        m._last_gates.detach().float()
        for m in self.modules()
        if isinstance(m, KANGatedDualDomainAttention)
    ]
    if not gates:
        return {}
    # Reduced on the gates' own device; a host-side accumulator forced one
    # sync per block, and .tolist() another (#1448).
    means = torch.stack(gates).mean(dim=0)
    return {
        "kan_gate/img": means[0],
        "kan_gate/kspace": means[1],
        "kan_gate/cross": means[2],
        "kan_gate/img_active_blocks": torch.full((), float(len(gates)), device=means.device),
    }


def get_differential_lr_param_groups(
    self,
    base_lr: float,
    weight_decay: float,
    *,
    kan_lr_ratio: float = 1.0,
    kan_weight_decay_ratio: float = 1.0,
    attention_gamma_lr_ratio: float = ATTENTION_GAMMA_LR_RATIO_DEFAULT,
) -> list[dict]:
    """Return AdamW-style parameter groups with the B-spline coefficients on a separate LR.

    OptimizerBuilder calls this if it's defined on the model, with the ratios of
    ``optimization.optimizer.category_groups``. The 'kan' group holds exactly the
    ``spline_weight`` of every ``KANLayer`` (including those inside
    ``KANAdaptiveDataConsistency``), trained at ``base_lr * kan_lr_ratio`` and
    ``weight_decay * kan_weight_decay_ratio``; 'main' holds everything else, base
    weights, gates and attention projections included. The group's size and fraction
    of the trainable model are kept on ``kan_param_group_record``.
    """
    groups, self.kan_param_group_record = build_kan_param_groups(
        self,
        base_lr=base_lr,
        weight_decay=weight_decay,
        lr_ratio=kan_lr_ratio,
        weight_decay_ratio=kan_weight_decay_ratio,
    )
    # Scalar DC trust weights (soft lambda, Wiener beta, FSDC lambda_hf) are not
    # regularised: decay would pull them towards distrusting the measurement.
    dc_layer = getattr(self, "dc_layer", None)
    trust = [
        p
        for p in (dc_layer.parameters() if dc_layer is not None else ())
        if p.requires_grad and p.ndim == 0
    ]
    if trust:
        trust_ids = {id(p) for p in trust}
        for group in groups:
            group["params"] = [p for p in group["params"] if id(p) not in trust_ids]
        groups = [g for g in groups if g["params"]]
        groups.append({"name": "dc_trust", "params": trust, "lr": base_lr, "weight_decay": 0.0})
    return split_attention_gamma_group(groups, self, base_lr, attention_gamma_lr_ratio)


def get_attention_gamma_telemetry(self) -> dict[str, torch.Tensor]:
    """Size of the attention residual scalars; empty without an attention block."""
    return attention_gamma_telemetry(self)


def get_parameter_norm_telemetry(self) -> dict[str, torch.Tensor]:
    """Norms of the learnable groups outside the trunk: DC layer, contrast embedding, attention."""
    return parameter_norm_telemetry(self)


def set_grad_checkpointing(self, enable: bool = True) -> None:
    """Enable activation checkpointing on the backbone.

    ``ModelBuilder`` probes for this method when
    ``optimization.gradient.enable_checkpointing`` is set; without it the
    builder falls back to a generic wrapper that only matches ``nn.Conv2d``/
    ``nn.Linear``/``nn.BatchNorm2d``. On this model that reaches 3.1 % of the
    parameter mass, because the network is built from ``ComplexConv2d``.
    Measured on the ``experiment_11`` shape (4 coils, 256x256, fp32),
    activations saved for backward — the term no ZeRO stage shards:

    =====  ==================  ===================
    Batch  no checkpointing    with checkpointing
    =====  ==================  ===================
    2      13317 MiB           681 MiB
    1      7051 MiB            341 MiB
    =====  ==================  ===================

    Against a fixed state of 1597 MiB (104.7 M params, Adam, fp32) the
    un-checkpointed B=2 total is what OOMs a 16 GB card.

    This is a **training-only** lever. ``_checkpointing_active()`` on the
    backbone requires ``self.training`` and ``torch.is_grad_enabled()``, so
    checkpointing is off under validation by design — there is nothing saved
    for backward to shrink there, and recomputing would be pure cost. A
    validation OOM is a different quantity (the sampler's transient working
    set) on a different device class, and is governed by
    ``validation.loader.chunk_size``; see
    ``DiffusionTrainingStrategy._sample_multistep_chunked``.

    Args:
        enable: Whether the backbone should checkpoint its blocks.
    """
    self.backbone.set_grad_checkpointing(enable)
