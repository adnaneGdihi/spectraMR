"""VAE generator input_size is required and must divide by the encoder stride."""

from __future__ import annotations

import pytest

from spectramr.models.generators.vae_generator import VAEGeneratorConfig


def test_missing_input_size_raises() -> None:
    with pytest.raises(ValueError, match="input_size"):
        VAEGeneratorConfig(hidden_dims=(8, 16))


def test_input_size_not_divisible_by_stride_raises() -> None:
    with pytest.raises(ValueError, match="divisible"):
        VAEGeneratorConfig(input_size=30, hidden_dims=(8, 16, 32))


def test_valid_input_size_accepted() -> None:
    cfg = VAEGeneratorConfig(input_size=256, hidden_dims=(32, 64, 128, 256, 512, 512, 512))
    assert cfg.input_size == 256


def test_vae_name_resolves_to_the_class_the_factory_builds() -> None:
    import inspect

    from spectramr.models.generators.vae_generator import VAEGenerator
    from spectramr.models.registry import get_model_class

    assert get_model_class("vae") is VAEGenerator
    assert get_model_class("vae_generator") is VAEGenerator
    # The audit validates model_kwargs against this signature, so input_size must be a parameter.
    assert "input_size" in inspect.signature(VAEGenerator.__init__).parameters


def test_both_registry_names_declare_the_same_capabilities() -> None:
    """``vae`` and ``vae_generator`` are one 2-D image class; the audit reads either name."""
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import MODEL_REGISTRY

    populate_model_registry()
    assert MODEL_REGISTRY["vae"]["class"] is MODEL_REGISTRY["vae_generator"]["class"]
    assert MODEL_REGISTRY["vae"].get("capabilities") == MODEL_REGISTRY["vae_generator"].get(
        "capabilities"
    )
