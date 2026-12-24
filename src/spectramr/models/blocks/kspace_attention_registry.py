"""Registry of the attention blocks the k-space U-Net down/up blocks build.

``KSpaceDownsampleBlock`` and ``KSpaceUpsampleBlock`` resolve ``attention_type``
here instead of through two ``if/elif`` chains. Each entry declares the
``kan_dual_domain_kwargs`` keys it reads; a declared key the selected attention
does not read is a defect (:func:`attention_kwargs_defects`), reported by the
audit through ``backbone_kwargs_defects`` and raised at build.

This registry owns the vocabulary: each name, the positions it builds at (down, up or
the ComplexUNet bottleneck) and the feature domains it supports. Which name a backbone
builds is :func:`spectramr.models.blocks.attention_plan.attention_plan`'s decision.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from torch import nn

from spectramr.models.blocks.attention import (
    CBAMSpatialAttention,
    ChannelAttention,
    ComplexChannelAttention,
    CrossContrastOLMPA,
    KernelizedAttention,
    LinearAttention,
    SparseAttention,
)
from spectramr.models.blocks.attention_domains import FEATURE_DOMAINS
from spectramr.models.blocks.dual_domain_attention import DualDomainAttention
from spectramr.models.blocks.dual_domain_attention_kan import (
    KANGatedDualDomainAttention,
    WaveletFreqAttentionBlock,
)
from spectramr.models.blocks.hermitian_null_space_attention import HermitianNullSpaceAttention
from spectramr.models.blocks.null_space_attention import NullSpaceDualDomainAttention

POSITIONS: frozenset[str] = frozenset({"down", "up", "bottleneck"})
_BLOCKS: frozenset[str] = frozenset({"down", "up"})


@dataclass(frozen=True)
class AttentionSite:
    """What a down/up block knows about the place its attention sits."""

    out_channels: int
    feature_domain: str
    time_embedding_dim: int | None
    use_complex_conv: bool


AttentionBuilder = Callable[[AttentionSite, Mapping[str, Any]], nn.Module]


@dataclass(frozen=True)
class KSpaceAttentionEntry:
    """One registered attention: its builder, the kwargs it reads, where it builds."""

    name: str
    builder: AttentionBuilder
    accepted_kwargs: frozenset[str]
    positions: frozenset[str]
    domains: frozenset[str]
    #: False when the builder returns ``nn.Identity``: no attention module sits at the site.
    builds_block: bool = True


_REGISTRY: dict[str, KSpaceAttentionEntry] = {}


def register_kspace_attention(
    name: str,
    *,
    domains: frozenset[str],
    accepted_kwargs: frozenset[str] | set[str] = frozenset(),
    positions: frozenset[str] = _BLOCKS,
    builds_block: bool = True,
) -> Callable[[AttentionBuilder], AttentionBuilder]:
    """Register ``builder`` for ``name`` at ``positions``, for the feature ``domains`` it supports."""
    if name in _REGISTRY:
        raise ValueError(f"attention_type {name!r} is already registered.")
    unknown = set(positions) - POSITIONS
    if unknown or not positions:
        raise ValueError(f"positions must be a non-empty subset of {sorted(POSITIONS)}.")
    if not domains or not set(domains) <= FEATURE_DOMAINS:
        raise ValueError(f"domains must be a non-empty subset of {sorted(FEATURE_DOMAINS)}.")

    def decorate(builder: AttentionBuilder) -> AttentionBuilder:
        _REGISTRY[name] = KSpaceAttentionEntry(
            name,
            builder,
            frozenset(accepted_kwargs),
            frozenset(positions),
            frozenset(domains),
            builds_block,
        )
        return builder

    return decorate


def registered_kspace_attention(position: str | None = None) -> frozenset[str]:
    """Registered names, or only those that build at ``position``."""
    if position is None:
        return frozenset(_REGISTRY)
    if position not in POSITIONS:
        raise ValueError(f"position must be one of {sorted(POSITIONS)}, got {position!r}.")
    return frozenset(n for n, e in _REGISTRY.items() if position in e.positions)


def kspace_attention_entry(attention_type: str) -> KSpaceAttentionEntry:
    """The registration of ``attention_type``; raises on a name this registry does not hold."""
    return _entry(attention_type, None)


def accepted_attention_kwargs(attention_type: str) -> frozenset[str]:
    """The ``kan_dual_domain_kwargs`` keys ``attention_type`` reads."""
    return _entry(attention_type, None).accepted_kwargs


def attention_kwargs_defects(attention_type: str, kwargs: Mapping[str, Any] | None) -> list[str]:
    """Declared ``kan_dual_domain_kwargs`` keys that ``attention_type`` never reads."""
    unread = sorted(set(kwargs or {}) - accepted_attention_kwargs(attention_type))
    if not unread:
        return []
    reads = sorted(accepted_attention_kwargs(attention_type)) or "no keys"
    return [
        f"kan_dual_domain_kwargs {unread} are not read by attention_type={attention_type!r} "
        f"(it reads {reads}). Remove them: an unread key leaves the arm believing it set "
        "something it did not."
    ]


def build_kspace_attention(
    attention_type: str, site: AttentionSite, kwargs: Mapping[str, Any] | None, *, position: str
) -> nn.Module:
    """Build the attention for ``attention_type`` at ``position``; raises on anything unbuildable."""
    entry = _entry(attention_type, position)
    if site.feature_domain not in entry.domains:
        raise ValueError(
            f"attention_type={attention_type!r} does not support feature_domain="
            f"{site.feature_domain!r} (supports: {sorted(entry.domains)})."
        )
    defects = attention_kwargs_defects(attention_type, kwargs)
    if defects:
        raise ValueError(defects[0])
    return entry.builder(site, dict(kwargs or {}))


def _entry(attention_type: str, position: str | None) -> KSpaceAttentionEntry:
    entry = _REGISTRY.get(attention_type)
    if entry is None or (position is not None and position not in entry.positions):
        names = registered_kspace_attention(position)
        where = "" if position is None else f" in the {position} block"
        raise ValueError(
            f"Unsupported attention_type: {attention_type!r}{where}; registered: {sorted(names)}."
        )
    return entry


def _signature_kwargs(cls: type, injected: set[str]) -> frozenset[str]:
    return frozenset(inspect.signature(cls).parameters) - injected


def _positional(site: AttentionSite) -> str:
    # Linear/kernelized attention are set operations over bins; k-space needs the grid code.
    return "kspace_grid" if site.feature_domain == "kspace" else "none"


@register_kspace_attention("none", domains=FEATURE_DOMAINS, builds_block=False)
def _build_none(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return nn.Identity()


@register_kspace_attention("self", domains=FEATURE_DOMAINS)
def _build_self(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return LinearAttention(
        site.out_channels,
        norm_type="instance",
        zero_init_output=False,
        positional=_positional(site),
    )


@register_kspace_attention("kernelized", domains=FEATURE_DOMAINS)
def _build_kernelized(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return KernelizedAttention(
        site.out_channels, zero_init_output=False, positional=_positional(site)
    )


@register_kspace_attention("sparse", domains=FEATURE_DOMAINS)
def _build_sparse(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return SparseAttention(site.out_channels, zero_init_output=False)


@register_kspace_attention("channel", domains=FEATURE_DOMAINS)
def _build_channel(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    # Interleaved complex features need one gain per complex channel; a
    # per-real-channel gate scales Re and Im differently and rotates phase.
    if site.use_complex_conv:
        return ComplexChannelAttention(site.out_channels)
    return ChannelAttention(site.out_channels)


@register_kspace_attention("spatial", domains=FEATURE_DOMAINS, positions=frozenset({"up"}))
def _build_spatial(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return CBAMSpatialAttention(7)


@register_kspace_attention("dual_domain", domains=FEATURE_DOMAINS)
def _build_dual_domain(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return DualDomainAttention(site.out_channels, feature_domain=site.feature_domain)


@register_kspace_attention(
    "null_space_dual_domain", domains=FEATURE_DOMAINS, accepted_kwargs={"num_heads"}
)
def _build_null_space(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return NullSpaceDualDomainAttention(
        site.out_channels,
        num_heads=int(kw.get("num_heads", 4)),
        feature_domain=site.feature_domain,
    )


@register_kspace_attention(
    "hermitian_null_space", domains=FEATURE_DOMAINS, accepted_kwargs={"num_features"}
)
def _build_hermitian(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return HermitianNullSpaceAttention(
        site.out_channels,
        num_features=int(kw.get("num_features", 32)),
        feature_domain=site.feature_domain,
    )


@register_kspace_attention(
    "kan_dual_domain",
    domains=FEATURE_DOMAINS,
    accepted_kwargs=_signature_kwargs(
        KANGatedDualDomainAttention, {"in_channels", "time_embedding_dim", "feature_domain"}
    ),
)
def _build_kan_dual_domain(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return KANGatedDualDomainAttention(
        in_channels=site.out_channels,
        time_embedding_dim=site.time_embedding_dim,
        feature_domain=site.feature_domain,
        **{"num_heads": 4, **kw},
    )


@register_kspace_attention(
    "wavelet_freq",
    domains=FEATURE_DOMAINS,
    accepted_kwargs=_signature_kwargs(WaveletFreqAttentionBlock, {"in_channels", "feature_domain"}),
)
def _build_wavelet_freq(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return WaveletFreqAttentionBlock(
        in_channels=site.out_channels,
        feature_domain=site.feature_domain,
        **{"num_heads": 4, **kw},
    )


# The bridge-only control: identity blocks, as ``none``, while the generator still builds the
# bridge PhaseSafeDualAttention, which it keys on ``attention_type != "none"``.
@register_kspace_attention("bridge_only", domains=FEATURE_DOMAINS, builds_block=False)
def _build_bridge_only(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return nn.Identity()


# Built by ComplexUNet after its bottleneck; it attends to the encoded source contrast.
@register_kspace_attention(
    "cross_contrast_olmpa",
    domains=FEATURE_DOMAINS,
    accepted_kwargs={"phase_safe_dim"},
    positions=frozenset({"bottleneck"}),
)
def _build_cross_contrast_olmpa(site: AttentionSite, kw: Mapping[str, Any]) -> nn.Module:
    return CrossContrastOLMPA(
        in_channels=site.out_channels,
        num_contrasts=1,  # one encoded source, projected to the trunk width
        phase_safe_dim=int(kw.get("phase_safe_dim", 128)),
        positional="kspace_grid",
    )
