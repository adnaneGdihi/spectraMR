"""Which attention a k-space backbone builds, and where: one owner for the whole decision.

``KSpaceColdDiffusionGenerator`` calls :func:`attention_plan` once; the audit witness, the
kwarg readership and the energy probe read the same answer. A backbone builds block
attention only through a seam named in :data:`ATTENTION_SEAM`, so a backbone missing
from the table refuses attention instead of silently dropping it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from spectramr.models.blocks.kspace_attention_registry import (
    kspace_attention_entry,
    registered_kspace_attention,
)
from spectramr.models.reconstruction.unet import AttentionType

__all__ = [
    "ATTENTION_SEAM",
    "BRIDGE_MIN_OUT_CHANNELS",
    "SEAM_COMPLEX",
    "SEAM_NONE",
    "SEAM_REAL",
    "AttentionPlan",
    "AttentionRefusal",
    "attention_plan",
    "attention_seam",
    "attention_sites",
    "fourier_bridge_built",
]

SEAM_NONE = "none"
SEAM_COMPLEX = "complex"
SEAM_REAL = "real"

#: Backbones with a block-attention seam, keyed on (force_pure_kspace, use_complex_conv).
#: ``unet`` under ``force_pure_kspace`` builds PureKSpaceUNet, which has none; with a
#: declared complex conv it builds ComplexUNet; otherwise ConfigurableResidualBlock.
ATTENTION_SEAM: dict[str, Callable[[bool, bool], str]] = {
    "complex_unet": lambda pure, complex_conv: SEAM_COMPLEX,
    "unet": lambda pure, complex_conv: (
        SEAM_NONE if pure else SEAM_COMPLEX if complex_conv else SEAM_REAL
    ),
}

#: The bridge attention needs two or more complex coils; the 1 -> 2 lift never crosses it.
BRIDGE_MIN_OUT_CHANNELS = 4


@dataclass(frozen=True)
class AttentionPlan:
    """The attention an arm builds: the name, its origin, each site and the bridge."""

    attention: str
    source: str  # "declared" | "default"
    block: str  # what the down/up blocks build; "none" is nn.Identity
    bottleneck: str
    bridge: bool
    bridge_reason: str


@dataclass(frozen=True)
class AttentionRefusal:
    """An ``attention_type`` this backbone cannot build, and why."""

    attention: str
    reason: str


def attention_seam(backbone_type: str, *, force_pure_kspace: bool, use_complex_conv: bool) -> str:
    """The seam ``backbone_type`` builds block attention through: complex, real or none."""
    rule = ATTENTION_SEAM.get(backbone_type)
    return SEAM_NONE if rule is None else rule(bool(force_pure_kspace), bool(use_complex_conv))


def fourier_bridge_built(backbone_type: str, *, force_pure_kspace: bool) -> bool:
    """Whether the generator wraps the backbone in a Fourier bridge; PureKSpaceUNet has none."""
    return not (force_pure_kspace and backbone_type == "unet")


def _sites(name: str, seam: str, backbone_type: str) -> tuple[str, str] | str:
    """``(block, bottleneck)`` for ``name`` on ``seam``, or why it cannot build there."""
    if seam == SEAM_NONE:
        built = "it builds PureKSpaceUNet, which" if backbone_type == "unet" else "it"
        # bridge_only builds no block either; whether the bridge can host it is judged after.
        if name in ("none", "bridge_only"):
            return "none", "none"
        return f"{built} has no attention seam"
    if seam == SEAM_REAL:
        real = sorted(e.value for e in AttentionType)
        if name not in real:
            return f"the real unet seam (ConfigurableResidualBlock) builds only {real}"
        return name, "none"
    entry = kspace_attention_entry(name)
    if {"down", "up"} <= entry.positions:
        return (name if entry.builds_block else "none"), "none"
    if entry.positions == {"bottleneck"}:
        return "none", name
    return f"it is registered only at {sorted(entry.positions)}, not at both down and up"


def attention_sites(
    backbone_type: str, declared: str | None, *, force_pure_kspace: bool, use_complex_conv: bool
) -> tuple[str, str] | AttentionRefusal:
    """``(block, bottleneck)`` that ``declared`` builds on ``backbone_type``, the bridge not judged.

    For a reader that does not know the bridge width (the kwarg readership, the
    ``kan_dual_domain_kwargs`` check); :func:`attention_plan` decides the bridge after it.
    """
    name = "none" if declared is None else declared
    known = registered_kspace_attention()
    if name not in known:
        return AttentionRefusal(
            name, f"attention_type={name!r} is unknown; valid: {sorted(known)}."
        )
    seam = attention_seam(
        backbone_type, force_pure_kspace=force_pure_kspace, use_complex_conv=use_complex_conv
    )
    sites = _sites(name, seam, backbone_type)
    if isinstance(sites, str):
        return AttentionRefusal(
            name,
            f"backbone_type={backbone_type!r} (force_pure_kspace={bool(force_pure_kspace)}) "
            f"cannot build attention_type={name!r}: {sites}. Set model_kwargs.attention_type "
            "to a name this backbone builds (none always is); complex_unet builds the "
            "k-space attention vocabulary.",
        )
    return sites


def attention_plan(
    backbone_type: str,
    declared: str | None,
    *,
    force_pure_kspace: bool,
    use_complex_conv: bool,
    out_channels: int | None,
) -> AttentionPlan | AttentionRefusal:
    """The attention ``backbone_type`` builds for ``declared``, or why it cannot.

    Args:
        backbone_type: The generator's resolved ``backbone_type``.
        declared: ``model_kwargs.attention_type``; ``None`` (absent) plans ``none``.
        force_pure_kspace: Whether the backbone runs on k-space features.
        use_complex_conv: Whether a complex convolution is declared.
        out_channels: The bridge's output width. ``None`` plans a network built outside a
            Fourier bridge (a bare ComplexUNet); unet under ``force_pure_kspace`` builds
            PureKSpaceUNet, which has none either. Without a bridge there is no bridge
            attention, so ``bridge_only`` refuses.
    """
    name = "none" if declared is None else declared
    source = "default" if declared is None else "declared"
    sites = attention_sites(
        backbone_type,
        declared,
        force_pure_kspace=force_pure_kspace,
        use_complex_conv=use_complex_conv,
    )
    if isinstance(sites, AttentionRefusal):
        return sites
    bridged = out_channels is not None and fourier_bridge_built(
        backbone_type, force_pure_kspace=force_pure_kspace
    )
    if not bridged and name == "bridge_only":
        return AttentionRefusal(
            name,
            f"attention_type='bridge_only' builds only the bridge attention, and this arm has "
            f"no Fourier bridge (backbone_type={backbone_type!r}, force_pure_kspace="
            f"{bool(force_pure_kspace)}, out_channels={out_channels}), so it would build no "
            "attention at all.",
        )
    if not bridged:
        bridge, reason = False, "no Fourier bridge"
    elif name == "none":
        bridge, reason = False, "attention_type is none"
    elif out_channels >= BRIDGE_MIN_OUT_CHANNELS:
        bridge, reason = True, "built"
    elif name == "bridge_only":
        return AttentionRefusal(
            name,
            f"attention_type='bridge_only' builds only the bridge attention, which needs "
            f"out_channels >= {BRIDGE_MIN_OUT_CHANNELS} (two complex coils); got {out_channels}, "
            "so the arm would build no attention at all.",
        )
    else:
        bridge = False
        reason = f"out_channels={out_channels} < 4 (needs two or more complex coils)"
    return AttentionPlan(name, source, *sites, bridge, reason)
