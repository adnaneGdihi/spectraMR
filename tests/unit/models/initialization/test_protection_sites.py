"""Every deliberate initialisation survives a non-default scheme (spec section 7, T4 and T5).

T4: one planted case per marked site, each with a twin that strips the marker and must
then fail (a conflict, a changed tensor, or the module missing from ``protected``), plus
the parameters that scope alone protects. T5 lives in ``test_cohort_sweep.py``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch
from torch import nn

from spectramr.config.schemas.initialization import InitializationConfigSchema
from spectramr.models.blocks.attention import (
    CrossContrastOLMPA,
    IdentityAtInitAttention,
    KernelizedAttention,
    LinearAttention,
    PhaseSafeDualAttention,
    WindowAttention,
)
from spectramr.models.blocks.complex_blocks import ComplexNAFBlock
from spectramr.models.blocks.complex_channel_gain import ComplexChannelGain
from spectramr.models.blocks.dual_domain_attention_kan import KANGatedDualDomainAttention
from spectramr.models.blocks.instrument_keyed_attention import _FrameAttention
from spectramr.models.blocks.kan_layer import KANLayer
from spectramr.models.blocks.kspace_geometry_gain import KSpaceGeometryGain
from spectramr.models.blocks.multi_contrast_kspace_attention import (
    MultiContrastKSpaceCrossAttention,
)
from spectramr.models.blocks.normalization import AdaptiveGroupNorm, ComplexAdaptiveGroupNorm
from spectramr.models.blocks.radial_band_gain import RadialBandGain
from spectramr.models.blocks.radial_band_tokens import RadialBandTokens
from spectramr.models.blocks.spade import SPADEBlock
from spectramr.models.blocks.unrolled_denoisers import ModlResidualCNN
from spectramr.models.generators.diffit_backbone import TimeDependentAttention
from spectramr.models.generators.diffusion_transformer_stem import DomainHead, adaln_projection
from spectramr.models.generators.kspace_former_backbone import KSpaceFormerBackbone
from spectramr.models.generators.uvit_backbone import UViTBackbone
from spectramr.models.initialization.initializer import (
    InitializationConflict,
    initialize_weights,
)
from spectramr.models.initialization.protection import (
    _MARKER,
    _PROTECTED_TYPES,
    init_protection,
)
from spectramr.models.layers.kan.fastkanconv import FastKANConvLayer

KAIMING = InitializationConfigSchema(scheme="kaiming_normal", nonlinearity="relu")

Getter = Callable[[nn.Module], list[nn.Module]]


@dataclass(frozen=True)
class Site:
    build: Callable[[], nn.Module]
    marked: Getter
    held: Callable[[nn.Module], list[torch.Tensor]]
    #: what stripping the marker does: "conflict", "changed" or "unlisted"
    twin: str


def _params(*names: str) -> Callable[[nn.Module], list[torch.Tensor]]:
    return lambda m: [m.get_parameter(n) for n in names]


def _all(getter: Getter) -> Callable[[nn.Module], list[torch.Tensor]]:
    return lambda m: [p for mod in getter(m) for p in mod.parameters()]


SITES: dict[str, Site] = {
    "complex_channel_gain": Site(
        lambda: ComplexChannelGain(8, 4),
        lambda m: [m.proj[1]],
        _all(lambda m: [m.proj[1]]),
        "conflict",
    ),
    "kspace_geometry_gain": Site(
        lambda: KSpaceGeometryGain(2, (4, 8)),
        lambda m: list(m.maps),
        _all(lambda m: list(m.maps)),
        "conflict",
    ),
    "adaln_projection": Site(
        lambda: adaln_projection(8, 2), lambda m: [m[1]], _all(lambda m: [m[1]]), "conflict"
    ),
    "diffit_time_qv": Site(
        lambda: TimeDependentAttention(8, 2),
        lambda m: [m.time_qv],
        _params("time_qv.weight", "time_qv.bias"),
        "conflict",
    ),
    "uvit_refine": Site(
        lambda: UViTBackbone(2, 2, image_size=16, dim=16, depth=3, heads=2, patch_size=4),
        lambda m: [m.refine],
        _params("refine.weight", "refine.bias"),
        "conflict",
    ),
    "adaptive_group_norm": Site(
        lambda: AdaptiveGroupNorm(4, 2, 8),
        lambda m: [m.proj],
        _params("proj.weight", "proj.bias"),
        "conflict",
    ),
    "complex_adaptive_group_norm": Site(
        lambda: ComplexAdaptiveGroupNorm(8, 2, 8),
        lambda m: [m.proj],
        _params("proj.weight", "proj.bias"),
        "conflict",
    ),
    "kernelized_attention": Site(
        lambda: KernelizedAttention(8, num_heads=2, num_features=8),
        lambda m: [m.out_proj],
        _params("out_proj.weight", "out_proj.bias"),
        "conflict",
    ),
    "window_attention": Site(
        lambda: WindowAttention(8, num_heads=2),
        lambda m: [m.proj],
        _params("proj.weight", "proj.bias"),
        "conflict",
    ),
    "linear_attention": Site(
        lambda: LinearAttention(8, num_heads=2),
        lambda m: [m.proj],
        _params("proj.weight_real", "proj.weight_imag"),
        "conflict",
    ),
    "multi_contrast_cross_attention": Site(
        lambda: MultiContrastKSpaceCrossAttention(4, n_heads=2, patch_size=2),
        lambda m: [m.proj],
        _params("proj.weight", "proj.bias"),
        "conflict",
    ),
    "kan_gated_smap_film": Site(
        lambda: KANGatedDualDomainAttention(
            8,
            num_heads=2,
            kan_hidden=4,
            condition_on_smaps=True,
            smap_film_hidden=4,
            feature_domain="kspace",
        ),
        lambda m: [m.smap_film_proj[-1]],
        _all(lambda m: [m.smap_film_proj[-1]]),
        "conflict",
    ),
    "frame_attention": Site(
        lambda: _FrameAttention(8, 2, 2, 0.0),
        lambda m: [m.out_proj],
        _params("out_proj.weight"),
        "conflict",
    ),
    "radial_band_tokens": Site(
        lambda: RadialBandTokens((4, 8), n_bands=4, n_rungs=3, token_dim=8),
        lambda m: list(m.write_heads),
        _all(lambda m: list(m.write_heads)),
        "conflict",
    ),
    "spade_near_identity_heads": Site(
        lambda: SPADEBlock(8, 2, hidden_channels=8, num_groups=2),
        lambda m: [m.gamma_conv, m.beta_conv],
        _all(lambda m: [m.gamma_conv, m.beta_conv]),
        "conflict",
    ),
    # F3: heads initialised small, not zero.
    "kspace_former_head": Site(
        lambda: KSpaceFormerBackbone(
            2, 2, image_size=16, dim=16, depth=1, heads=2, patch_size=4, stem_channels=4
        ),
        lambda m: [m.head],
        _params("head.weight"),
        "changed",
    ),
    "domain_head_proj": Site(
        lambda: DomainHead(16, 2, 4),
        lambda m: [m.proj],
        _params("proj.weight", "proj.bias"),
        "changed",
    ),
    # F2: KAN layers are protected whole.
    "fast_kan_conv_layer": Site(
        lambda: FastKANConvLayer(2, 4, 3), lambda m: [m], _all(lambda m: [m]), "changed"
    ),
    "kan_layer": Site(lambda: KANLayer(4, 2), lambda m: [m], _all(lambda m: [m]), "unlisted"),
}


def _root(block: nn.Module) -> nn.Module:
    # A plain layer beside the block, so a scheme always has something to write.
    return nn.ModuleDict({"block": block, "filler": nn.Linear(4, 4)})


@pytest.mark.parametrize("site", sorted(SITES))
def test_marked_site_survives(site: str) -> None:
    spec = SITES[site]
    torch.manual_seed(0)
    root = _root(spec.build())
    held = [t.detach().clone() for t in spec.held(root["block"])]
    report = initialize_weights(root, KAIMING, seed=1)
    after = spec.held(root["block"])
    assert all(torch.equal(a, b) for a, b in zip(held, after, strict=True))
    marked = {id(m) for m in spec.marked(root["block"])}
    names = {n for n, m in root.named_modules() if id(m) in marked}
    assert names <= set(report.protected), (names, report.protected)


@pytest.mark.parametrize("site", sorted(SITES))
def test_stripping_the_marker_turns_the_site_red(
    site: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = SITES[site]
    torch.manual_seed(0)
    root = _root(spec.build())
    for module in spec.marked(root["block"]):
        if init_protection(module) is not None:
            del module.__dict__[_MARKER]
            continue
        declared = [k for k in type(module).__mro__ if k in _PROTECTED_TYPES]
        assert declared, "the site lost its declaration"
        for klass in declared:
            monkeypatch.delitem(_PROTECTED_TYPES, klass)
    held = [t.detach().clone() for t in spec.held(root["block"])]
    if spec.twin == "conflict":
        with pytest.raises(InitializationConflict):
            initialize_weights(root, KAIMING, seed=1)
        return
    report = initialize_weights(root, KAIMING, seed=1)
    if spec.twin == "changed":
        after = spec.held(root["block"])
        assert not all(torch.equal(a, b) for a, b in zip(held, after, strict=True))
    else:
        assert "block" not in report.protected


SCOPED: dict[str, tuple[Callable[[], nn.Module], Callable[[nn.Module], list[torch.Tensor]]]] = {
    "modl_last_bn_weight": (
        lambda: ModlResidualCNN(features=4, layers=3, momentum=0.1),
        lambda m: [m.net[-1].weight],
    ),
    "naf_beta_gamma": (lambda: ComplexNAFBlock(4), _params("beta", "gamma")),
    "identity_at_init_gamma": (
        lambda: IdentityAtInitAttention(KernelizedAttention(8, 2, 8, zero_init_output=False)),
        _params("gamma"),
    ),
    "phase_safe_gamma": (lambda: PhaseSafeDualAttention(8, num_heads=2), _params("gamma")),
    "olmpa_out_scale": (
        lambda: CrossContrastOLMPA(8, num_contrasts=2, phase_safe_dim=8),
        _params("out_scale"),
    ),
    "radial_band_gain_gamma": (lambda: RadialBandGain(n_bands=4, hidden=8), _params("gamma")),
}


@pytest.mark.parametrize("case", sorted(SCOPED))
def test_scope_protected_parameters_survive(case: str) -> None:
    build, held = SCOPED[case]
    torch.manual_seed(0)
    root = _root(build())
    before = [t.detach().clone() for t in held(root["block"])]
    report = initialize_weights(root, KAIMING, seed=1)
    assert all(torch.equal(a, b) for a, b in zip(before, held(root["block"]), strict=True))
    if case == "olmpa_out_scale":
        assert any(n.startswith("block.W_q") for n in report.skipped["parametrized"])
