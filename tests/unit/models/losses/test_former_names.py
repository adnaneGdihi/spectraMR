"""The frozen former-alias table: read only to name a replacement in an error."""

from __future__ import annotations

import pytest

import spectramr.models.losses  # noqa: F401  -- import-time registration
from spectramr.models.losses.former_names import RETIRED_LOSS_NAMES
from spectramr.models.losses.registry import LossRegistry, create_loss


def test_no_former_alias_is_a_registered_name() -> None:
    registered = set(LossRegistry.list_available())
    assert {a for a in RETIRED_LOSS_NAMES if a in registered} == set()


def test_every_target_is_a_registered_loss() -> None:
    registered = set(LossRegistry.list_available())
    assert {c for c in RETIRED_LOSS_NAMES.values() if c not in registered} == set()


@pytest.mark.parametrize("former", ["mse", "mae", "kl_divergence"])
def test_a_former_alias_raises_naming_its_canonical(former: str) -> None:
    with pytest.raises(ValueError, match=f"use '{RETIRED_LOSS_NAMES[former]}'"):
        create_loss(former)


def test_the_table_is_never_used_to_resolve() -> None:
    assert not LossRegistry.is_registered("mse")
    assert LossRegistry.get_loss_class("mae") is None


def test_robust_ssdu_is_not_a_loss_and_raises_naming_the_live_ones() -> None:
    """It folded onto multi_mask_ssdu, which refuses the one split a Robust SSDU arm runs."""
    from spectramr.models.losses.former_names import RETIRED_LOSS_NOTES, retired_loss_hint

    assert "robust_ssdu" not in RETIRED_LOSS_NAMES
    assert not LossRegistry.is_registered("robust_ssdu")
    assert {n for n in RETIRED_LOSS_NOTES if LossRegistry.is_registered(n)} == set()
    with pytest.raises(ValueError, match=r"multi_mask_ssdu.*num_masks > 1.*'ssdu'"):
        create_loss("robust_ssdu")
    assert "'ssdu' loss" in retired_loss_hint("Robust_SSDU")
    assert retired_loss_hint("mse") == f" 'mse' is a retired spelling; use {RETIRED_LOSS_NAMES['mse']!r}."
    assert retired_loss_hint("ssdu") == ""
