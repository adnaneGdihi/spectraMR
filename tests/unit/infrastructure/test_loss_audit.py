"""``verify_startup_losses``: the registry-only startup loss check."""

import pytest

from spectramr.infrastructure.loss_audit import verify_startup_losses


def _loss_config_stub(*, kspace=(), image=(), complex_=()):
    """Minimal stand-in for LossConfigSchema with list-based loss blocks."""
    from types import SimpleNamespace

    return SimpleNamespace(
        kspace_losses=[SimpleNamespace(name=n) for n in kspace],
        image_losses=[SimpleNamespace(name=n) for n in image],
        complex_losses=[SimpleNamespace(name=n) for n in complex_],
    )


def test_verify_startup_losses_passes_for_registered(monkeypatch):
    """Registry-only check: passes (and constructs nothing) for known names."""
    from spectramr.models.losses.registry import LossRegistry

    monkeypatch.setattr(LossRegistry, "is_registered", lambda name: True)
    cfg = _loss_config_stub(image=("l1", "perceptual"), kspace=("ssim",))
    assert verify_startup_losses(cfg) is True


def test_verify_startup_losses_raises_for_unregistered(monkeypatch):
    """A list-based loss name that is not registered fails fast."""
    from spectramr.models.losses.registry import LossRegistry

    monkeypatch.setattr(
        LossRegistry, "is_registered", lambda name: name != "not_a_loss"
    )
    monkeypatch.setattr(LossRegistry, "list_selectable", lambda: ["l1", "ssim"])
    cfg = _loss_config_stub(image=("l1", "not_a_loss"))
    with pytest.raises(RuntimeError, match="Loss configuration validation failed"):
        verify_startup_losses(cfg)


def test_verify_startup_losses_does_not_build_losses(monkeypatch):
    """Regression: the startup check must not build a loss stack; the director owns that."""
    from spectramr.infrastructure.training.builders.loss_builder import LossBuilder
    from spectramr.models.losses.registry import LossRegistry

    def _boom(*_a, **_k):  # pragma: no cover - must never be called
        raise AssertionError("verify_startup_losses must not build losses")

    monkeypatch.setattr(LossBuilder, "__init__", _boom)
    monkeypatch.setattr(LossRegistry, "is_registered", lambda name: True)
    assert verify_startup_losses(_loss_config_stub(image=("perceptual",))) is True


def test_verify_startup_losses_refuses_a_strategys_own_term():
    with pytest.raises(RuntimeError, match="weighted_mse: a term only its strategy can call"):
        verify_startup_losses(_loss_config_stub(image=("weighted_mse",)))
