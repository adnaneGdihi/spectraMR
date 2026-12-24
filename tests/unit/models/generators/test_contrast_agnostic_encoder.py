"""contrast_agnostic_encoder: the registry builds the real encoder, and it projects."""

from __future__ import annotations

import warnings

import pytest
import torch

from spectramr.models.generators.contrast_agnostic_encoder import ContrastAgnosticEncoder

_TINY = {"base_channels": 4, "depth": 2, "projector_depth": 2, "projector_hidden_dim": 16}


def _factory():
    from spectramr.models.init_registry import populate_model_registry

    populate_model_registry()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from spectramr.models.factories.model_factory import ModelFactory

        return ModelFactory()


def test_registry_builds_the_real_encoder_through_the_factory() -> None:
    from spectramr.models.registry import MODEL_REGISTRY

    model = _factory().create_generator(
        model_type="contrast_agnostic_encoder",
        in_channels=1,
        out_channels=8,
        _declared_keys=frozenset(_TINY),
        **_TINY,
    )
    assert MODEL_REGISTRY["contrast_agnostic_encoder"]["class"] is ContrastAgnosticEncoder
    assert isinstance(model, ContrastAgnosticEncoder)
    out = model.eval()(torch.randn(3, 1, 16, 16))
    assert out["projection"].shape == (3, 8)
    assert out["embedding"].shape == (3, 16)  # base 4 * 2**depth
    assert out["features"].shape == (3, 16, 4, 4)


def _judge_refuses(model_type: str, key: str, value: object) -> str:
    """The message the settings-level judge raises for an undeclared ``model_kwargs`` key."""
    import yaml

    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.builders.model_kwarg_relocations import (
        refuse_misplaced_model_kwargs,
    )
    from tests.utils.minimal_settings import _FIXTURE_DIR

    raw = yaml.safe_load((_FIXTURE_DIR / "reconstruction.yaml").read_text())
    raw["model"] = {"model_type": model_type, "model_kwargs": {key: value}}
    with pytest.raises(ValueError, match="never reaches") as info:
        refuse_misplaced_model_kwargs(TrainingSettings.settings_from_dict(raw))
    return str(info.value)


def test_an_unread_knob_raises() -> None:
    """The judge refuses it from the arm's settings; the constructor refuses it again."""
    assert "use_momentum_encoder" in _judge_refuses(
        "contrast_agnostic_encoder", "use_momentum_encoder", True
    )
    with pytest.raises(TypeError, match="use_momentum_encoder"):
        _factory().create_generator(
            model_type="contrast_agnostic_encoder",
            in_channels=1,
            out_channels=8,
            _declared_keys=frozenset({"use_momentum_encoder"}),
            use_momentum_encoder=True,
        )


def test_torchio_depth_axis_is_accepted_and_bad_sizes_raise() -> None:
    model = ContrastAgnosticEncoder(**_TINY).eval()
    assert model(torch.randn(2, 1, 16, 16, 1))["projection"].shape == (2, 128)
    with pytest.raises(ValueError, match="depth"):
        ContrastAgnosticEncoder(depth=0)
    with pytest.raises(ValueError, match="2-D"):
        ContrastAgnosticEncoder(spatial_dims=3)
