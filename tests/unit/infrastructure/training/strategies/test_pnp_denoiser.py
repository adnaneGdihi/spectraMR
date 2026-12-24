"""``pnp_denoiser``: the spectral-norm denoiser builder of ``PnPStrategy``."""

from __future__ import annotations

from types import SimpleNamespace

from spectramr.infrastructure.training.strategies.pnp_denoiser import build_spectral_denoiser


def test_no_denoiser_is_built_when_pnp_is_disabled() -> None:
    strategy = SimpleNamespace(_pnp_cfg=SimpleNamespace(enabled=False))
    assert build_spectral_denoiser(strategy) is None


def test_an_existing_denoiser_is_returned_unchanged() -> None:
    sentinel = object()
    assert build_spectral_denoiser(SimpleNamespace(_denoiser=sentinel)) is sentinel
