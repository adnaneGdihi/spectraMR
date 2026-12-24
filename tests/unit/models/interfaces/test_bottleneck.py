"""The bottleneck declaration: ComplexUNet declares, the cold-diffusion wrappers delegate or raise.

The methods are called on stand-in ``self`` objects, so no real model is built.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch.nn as nn

from spectramr.models.generators.complex_unet import ComplexUNet
from spectramr.models.generators.kspace_cold_diffusion_generator import (
    FourierBridgeNetwork,
    KSpaceColdDiffusionGenerator,
)
from spectramr.models.interfaces.bottleneck import (
    BottleneckNotDeclaredError,
    ExposesBottleneck,
    delegated_bottleneck,
)


class _Declared:
    def __init__(self) -> None:
        self.norm = nn.Identity()

    def bottleneck_module(self) -> nn.Module:
        return self.norm

    def bottleneck_layout(self) -> str:
        return "interleaved_complex"


class PureKSpaceStandIn:
    """Stands in for a backbone that declares nothing (PureKSpaceUNet)."""


def test_complex_unet_declares_its_post_norm_bottleneck() -> None:
    norm = nn.Identity()
    stub = SimpleNamespace(norm_bottleneck=norm)
    assert ComplexUNet.bottleneck_module(stub) is norm
    assert ComplexUNet.bottleneck_layout(stub) == "interleaved_complex"
    assert issubclass(ComplexUNet, ExposesBottleneck)


@pytest.mark.parametrize("owner", [FourierBridgeNetwork, KSpaceColdDiffusionGenerator])
def test_wrappers_delegate_two_levels_deep(owner: type) -> None:
    inner = _Declared()
    bridge = SimpleNamespace(backbone=inner)
    bridge.bottleneck_module = lambda: FourierBridgeNetwork.bottleneck_module(bridge)
    bridge.bottleneck_layout = lambda: FourierBridgeNetwork.bottleneck_layout(bridge)
    outer = SimpleNamespace(backbone=bridge if owner is KSpaceColdDiffusionGenerator else inner)
    assert owner.bottleneck_module(outer) is inner.norm
    assert owner.bottleneck_layout(outer) == "interleaved_complex"


def test_an_undeclared_backbone_raises_naming_it() -> None:
    outer = SimpleNamespace(backbone=PureKSpaceStandIn())
    with pytest.raises(BottleneckNotDeclaredError, match="PureKSpaceStandIn"):
        KSpaceColdDiffusionGenerator.bottleneck_module(outer)


def test_signals_reach_only_the_listener_in_scope_and_folds_nest() -> None:
    from spectramr.models.interfaces.bottleneck import (
        batch_fold,
        chunk_finished,
        chunks_started,
        current_batch_fold,
        listening_to_chunks,
    )

    seen: list[object] = []
    listener = SimpleNamespace(
        chunks_started=lambda: seen.append("start"), chunk_finished=seen.append
    )
    chunk_finished(9)  # no listener: inert
    with listening_to_chunks(listener):
        chunks_started()
        chunk_finished(2)
    chunk_finished(3)
    assert seen == ["start", 2]
    with batch_fold(4):
        assert current_batch_fold() == 4
        with batch_fold(3):  # an inner fold composes with the outer one
            assert current_batch_fold() == 12
        assert current_batch_fold() == 4
    assert current_batch_fold() == 1


def test_delegated_bottleneck_returns_a_declared_backbone() -> None:
    inner = _Declared()
    assert delegated_bottleneck(object(), inner) is inner
