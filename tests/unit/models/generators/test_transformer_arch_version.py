"""A checkpoint from another token-backbone architecture fails by name instead of loading."""

from __future__ import annotations

import pytest
import torch.nn as nn

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators.transformer_arch_version import (
    TRANSFORMER_ARCH_VERSION,
    TRANSFORMER_ARCH_VERSION_KEY,
    stamp_transformer_arch,
)


def _stamped() -> nn.Module:
    module = nn.Linear(3, 3)
    stamp_transformer_arch(module)
    return module


def test_a_same_version_checkpoint_loads() -> None:
    source, target = _stamped(), _stamped()
    target.load_state_dict(source.state_dict())
    assert int(getattr(target, TRANSFORMER_ARCH_VERSION_KEY)) == TRANSFORMER_ARCH_VERSION


def test_an_unstamped_checkpoint_is_refused_even_when_every_key_matches() -> None:
    """PLANTED: a v1 checkpoint has the same weight keys and no stamp."""
    state = _stamped().state_dict()
    state.pop(TRANSFORMER_ARCH_VERSION_KEY)
    with pytest.raises(ConfigurationError, match="architecture v1"):
        _stamped().load_state_dict(state, strict=False)


def test_a_nested_backbone_is_checked_under_its_prefix() -> None:
    parent = nn.Sequential(_stamped())
    state = parent.state_dict()
    state[f"0.{TRANSFORMER_ARCH_VERSION_KEY}"].fill_(TRANSFORMER_ARCH_VERSION + 1)
    with pytest.raises(ConfigurationError, match=f"v{TRANSFORMER_ARCH_VERSION + 1}"):
        nn.Sequential(_stamped()).load_state_dict(state)


def _backbones() -> list[nn.Module]:
    from spectramr.models.generators.diffit_backbone import DiffiTBackbone
    from spectramr.models.generators.dit_backbone import DiTBackbone
    from spectramr.models.generators.hat_backbone import HATBackbone
    from spectramr.models.generators.kspace_ar_backbone import KSpaceARBackbone
    from spectramr.models.generators.kspace_masked_backbone import KSpaceMaskedBackbone
    from spectramr.models.generators.uvit_backbone import UViTBackbone

    patch = {"in_channels": 4, "out_channels": 4, "image_size": 8, "dim": 8, "heads": 2}
    lines = {"in_channels": 4, "out_channels": 4, "image_size": 8, "dim": 8, "depth": 1, "heads": 2}
    return [
        DiTBackbone(**patch, depth=1, patch_size=4),
        UViTBackbone(**patch, depth=3, patch_size=4),
        DiffiTBackbone(**patch, depth=1, patch_size=4),
        HATBackbone(in_channels=4, out_channels=4, dim=8, depth=1, heads=2, window_size=4),
        KSpaceARBackbone(**lines),
        KSpaceMaskedBackbone(**lines),
    ]


@pytest.mark.parametrize("index", range(6))
def test_every_token_backbone_refuses_an_unstamped_checkpoint(index: int) -> None:
    net = _backbones()[index]
    state = net.state_dict()
    state.pop(TRANSFORMER_ARCH_VERSION_KEY)
    with pytest.raises(ConfigurationError, match=type(net).__name__):
        net.load_state_dict(state, strict=False)
