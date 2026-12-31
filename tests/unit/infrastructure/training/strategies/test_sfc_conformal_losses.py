"""``sfc_conformal_losses``: helpers and step inputs of the SFC / conformal k-space strategies."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.strategies.sfc_conformal_losses import (
    _complex_as_image,
    _image_as_complex,
    _inline_weight,
    noised_target,
)


def test_image_complex_round_trip_for_paired_channels() -> None:
    x = torch.randn(2, 4, 3, 3)
    assert torch.equal(_complex_as_image(_image_as_complex(x), like=x), x)


def test_odd_real_channel_count_raises() -> None:
    with pytest.raises(ValueError, match="cannot pair"):
        _image_as_complex(torch.zeros(1, 3, 2, 2))


def test_undeclared_inline_weight_raises() -> None:
    with pytest.raises(ValueError, match="declare"):
        _inline_weight({"l1": 1.0}, "l2", "l2", "Owner")


def test_the_noised_target_is_what_the_model_is_declared_to_read() -> None:
    from types import SimpleNamespace

    declared = {}
    strategy = SimpleNamespace(
        sigma_min=0.1, sigma_max=0.5, _declare_model_input=lambda t, **_: declared.update(t)
    )
    x = torch.ones(2, 1, 2, 2)
    prepared = noised_target(strategy, x)
    assert prepared.model_input is declared["noisy"]
    assert prepared.batch_context["target"] is x
