"""The diffusion wrappers take their denoiser as a ``{type, params}`` node; its channels default.

Planted per wrapper: the channels default to the data's, a declared inner width wins, an
undeclared param is refused, and a module instance is no longer a denoiser. The factory builds
each wrapper through the generic route.
"""

from __future__ import annotations

import warnings

import pytest
from torch import nn

from spectramr.models.generators.chi_square_diffusion_generator import ChiSquareDiffusionGenerator
from spectramr.models.generators.cold_diffusion_generator import ColdDiffusionGenerator
from spectramr.models.generators.laplace_diffusion_generator import LaplaceDiffusionGenerator
from spectramr.models.generators.rician_diffusion_generator import RicianDiffusionGenerator
from spectramr.models.generators.score_based_diffusion_generator import (
    ScoreBasedDiffusionGenerator,
)
from tests.utils.tiny_children import TinyStrict, register_tiny

_WRAPPERS = {
    "laplace_diffusion_generator": LaplaceDiffusionGenerator,
    "rician_diffusion": RicianDiffusionGenerator,
    "score_based_diffusion": ScoreBasedDiffusionGenerator,
    "cold_diffusion": ColdDiffusionGenerator,
    "chi_square_diffusion": ChiSquareDiffusionGenerator,
}
_ROUTED = (
    *_WRAPPERS,
    "laplace_diffusion",
    "rician_diffusion_generator",
    "score_based_diffusion_generator",
)


@pytest.fixture(autouse=True)
def _tiny(monkeypatch: pytest.MonkeyPatch) -> None:
    register_tiny(monkeypatch)


def _factory():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from spectramr.models.factories.model_factory import ModelFactory

        return ModelFactory()


def _build(name: str, node: object, **kwargs: object):
    return _factory().create_generator(
        name,
        in_channels=3,
        out_channels=2,
        denoising_model=node,
        timesteps=4,
        device="cpu",
        **kwargs,
    )


@pytest.mark.parametrize("name", sorted(_WRAPPERS))
def test_the_inner_channels_default_to_the_data_channels(name: str) -> None:
    inner = _build(name, {"type": "_tiny_strict"}).denoising_model
    assert isinstance(inner, TinyStrict)
    assert (inner.conv.in_channels, inner.conv.out_channels) == (3, 2)


@pytest.mark.parametrize("name", sorted(_WRAPPERS))
def test_a_declared_inner_width_wins_over_the_default(name: str) -> None:
    node = {"type": "_tiny_strict", "params": {"in_channels": 16, "width": 5}}
    inner = _build(name, node).denoising_model
    assert (inner.conv.in_channels, inner.conv.out_channels, inner.width) == (16, 2, 5)


@pytest.mark.parametrize("name", sorted(_WRAPPERS))
def test_an_undeclared_param_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="declares no parameter 'nope'"):
        _build(name, {"type": "_tiny_strict", "params": {"nope": 1}})


@pytest.mark.parametrize("name", sorted(_WRAPPERS))
def test_a_module_instance_is_not_a_denoiser(name: str) -> None:
    with pytest.raises(ValueError, match=r"must be \{type, params\}"):
        _build(name, nn.Linear(1, 1))


@pytest.mark.parametrize("name", _ROUTED)
def test_the_factory_routes_every_wrapper_name_generically(name: str) -> None:
    route, cls = _factory().model_creator.generator_kwargs_route(name)
    assert route == "direct" and cls is not None


def test_the_wrapper_slots_are_unswept_and_default_the_channels() -> None:
    from spectramr.models.child_slots import child_slots

    for cls in _WRAPPERS.values():
        slot = child_slots(cls)["denoising_model"]
        assert slot.defaulted == {"in_channels", "out_channels"} and not slot.swept
        assert not slot.forced
