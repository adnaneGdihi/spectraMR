"""`_BackboneAlias` wrappers take their backbone as a ``{type, params}`` node."""

from __future__ import annotations

import warnings

import pytest
import torch

from spectramr.infrastructure.training.strategies.mixins.utils import (
    _callable_accepts_kwarg,
    timestep_kwarg_for,
)
from spectramr.models.child_slots import child_node_defects


def _factory():
    from spectramr.models.init_registry import populate_model_registry

    populate_model_registry()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from spectramr.models.factories.model_factory import ModelFactory

        return ModelFactory()


def _create(model_type: str, **kwargs):
    return _factory().create_generator(
        model_type=model_type, in_channels=2, out_channels=1, **kwargs
    )


def test_backbone_node_reaches_the_wrapper() -> None:
    from spectramr.models.generators.unet_generator import UNetGenerator

    assert isinstance(_create("loupe", backbone={"type": "unet"}).backbone, UNetGenerator)


class _TinyBackbone(torch.nn.Module):
    """Explicit signature: an undeclared knob must raise, not vanish."""

    def __init__(
        self, in_channels: int = 1, out_channels: int = 1, spatial_dims: int = 2, width: int = 4
    ) -> None:
        super().__init__()
        self.width = width
        self.spatial_dims = spatial_dims
        self.conv = torch.nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


@pytest.fixture
def tiny() -> str:
    from spectramr.models.registry import MODEL_REGISTRY

    _factory()
    entry = {**MODEL_REGISTRY["configurable_unet"], "class": _TinyBackbone}
    mp = pytest.MonkeyPatch()
    mp.setitem(MODEL_REGISTRY, "_tiny_backbone", entry)
    yield "_tiny_backbone"
    mp.undo()


def test_declared_param_reaches_the_backbone(tiny: str) -> None:
    model = _create("loupe", backbone={"type": tiny, "params": {"width": 7}})
    assert isinstance(model.backbone, _TinyBackbone)
    assert model.backbone.width == 7


def test_the_parent_sets_the_channels_and_spatial_dims(tiny: str) -> None:
    model = _create("scas", spatial_dims=2, backbone={"type": tiny})
    assert (model.backbone.conv.in_channels, model.backbone.conv.out_channels) == (2, 1)
    for key in ("in_channels", "out_channels", "spatial_dims"):
        defects = child_node_defects(type(model), "backbone", {"type": tiny, "params": {key: 3}})
        assert any(f"backbone.params.{key} is set by the parent" in d for d in defects)


def test_undeclared_param_raises(tiny: str) -> None:
    with pytest.raises(ValueError, match="field_conditioning_dim"):
        _create("scas", backbone={"type": tiny, "params": {"field_conditioning_dim": 32}})


def test_strategy_owned_keys_are_accepted_and_not_forwarded(tiny: str) -> None:
    pilot = _create("pilot", backbone={"type": tiny}, n_shots=50, samples_per_shot=256)
    assert isinstance(pilot.backbone, _TinyBackbone)
    loupe = _create("loupe", backbone={"type": tiny}, share_across_coils=True)
    assert isinstance(loupe.backbone, _TinyBackbone)
    assert isinstance(
        _create("bald_active_recon", backbone={"type": tiny}, num_posterior_samples=4).backbone,
        _TinyBackbone,
    )


def test_an_unregistered_backbone_type_raises_listing_the_registry() -> None:
    with pytest.raises(ValueError, match="'nope' is not a registered"):
        _create("scas", backbone={"type": "nope"})


def test_the_old_flat_spelling_is_refused() -> None:
    with pytest.raises(ValueError, match=r"must be \{type, params\}"):
        _create("scas", backbone="configurable_unet")


def test_the_default_backbone_is_configurable_unet() -> None:
    from spectramr.models._v6_1_registrations import BALDActiveReconModel, LOUPEModel
    from spectramr.models.child_slots import child_default

    assert child_default(LOUPEModel, "backbone").type == "configurable_unet"
    assert child_default(BALDActiveReconModel, "backbone").type == "configurable_unet"


class _TimedBackbone(_TinyBackbone):
    def forward(self, x: torch.Tensor, timesteps: torch.Tensor | None = None) -> torch.Tensor:
        return self.conv(x) if timesteps is None else self.conv(x) + timesteps.view(-1, 1, 1, 1)


@pytest.fixture
def timed(monkeypatch: pytest.MonkeyPatch) -> str:
    from spectramr.models.registry import MODEL_REGISTRY

    _factory()
    entry = {**MODEL_REGISTRY["configurable_unet"], "class": _TimedBackbone}
    monkeypatch.setitem(MODEL_REGISTRY, "_timed_backbone", entry)
    return "_timed_backbone"


ALIASES = ("loupe", "pilot", "bald_active_recon", "scas", "diffusion")


@pytest.mark.parametrize("model_type", ALIASES)
def test_the_wrapper_reports_its_own_backbones_signature(model_type, tiny, timed) -> None:
    """Both answers from one class, so neither the class nor the cache can hold them."""
    plain = _create(model_type, backbone={"type": tiny})
    aware = _create(model_type, backbone={"type": timed})
    assert not _callable_accepts_kwarg(plain.forward, "timesteps")
    assert timestep_kwarg_for(plain.forward) is None
    assert _callable_accepts_kwarg(aware.forward, "timesteps")
    assert not _callable_accepts_kwarg(aware.forward, "mask")
    x, t = torch.randn(2, 2, 8, 8), torch.ones(2)
    torch.testing.assert_close(aware(x, timesteps=t), aware(x) + 1)
    with pytest.raises(TypeError, match="timesteps"):
        plain(x, timesteps=t)
