"""``sfc_conformal_losses``: helpers and loss bodies of the SFC / conformal k-space strategies."""

from __future__ import annotations

import pytest
import torch

from spectramr.infrastructure.training.strategies.sfc_conformal_losses import (
    _complex_as_image,
    _image_as_complex,
    _inline_weight,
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


def test_adaptive_terms_without_a_scan_order_return_the_l1_recon() -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.sfc_conformal_losses import (
        adaptive_sfc_terms,
    )

    strategy = SimpleNamespace(
        sfc=None, generator_model=lambda x: 2.0 * x, _live_loss_weight=lambda name: 1.0
    )
    x = torch.ones(1, 1, 2, 2)
    out, recon = adaptive_sfc_terms(strategy, x, x)
    assert torch.equal(recon, 2.0 * x)
    assert float(out["g_total_loss"]) == 1.0
