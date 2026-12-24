"""``mark_init_protected``: the declared marker and its validation."""

from __future__ import annotations

import copy

import pytest
from torch import nn

from spectramr.models.initialization import init_protection, mark_init_protected


def test_marks_the_subtree_and_returns_the_module() -> None:
    lin = nn.Linear(2, 2)
    assert mark_init_protected(lin, "zero gate") is lin
    assert init_protection(lin) == ("zero gate", None)


def test_survives_deepcopy_and_stays_out_of_the_state_dict() -> None:
    lin = mark_init_protected(nn.Linear(2, 2), "zero gate", params=("bias",))
    assert init_protection(copy.deepcopy(lin)) == ("zero gate", ("bias",))
    assert set(lin.state_dict()) == {"weight", "bias"}


def test_an_unmarked_module_has_no_protection() -> None:
    assert init_protection(nn.Linear(2, 2)) is None


@pytest.mark.parametrize(
    ("reason", "params", "match"),
    [
        ("", None, "non-empty reason"),
        ("  ", None, "non-empty reason"),
        ("x", (), "protects nothing"),
        ("x", ("gamma",), "no parameter"),
    ],
)
def test_refusals(reason: str, params: tuple[str, ...] | None, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        mark_init_protected(nn.Linear(2, 2), reason, params=params)


def test_a_missing_bias_cannot_be_protected() -> None:
    with pytest.raises(ValueError, match="no parameter"):
        mark_init_protected(nn.Linear(2, 2, bias=False), "x", params=("bias",))


def test_a_type_declaration_covers_subclasses_and_needs_a_reason() -> None:
    from spectramr.models.initialization.protection import (
        _PROTECTED_TYPES,
        init_protected_type,
        protected_type_reason,
    )

    class Base(nn.Module):
        pass

    class Child(Base):
        pass

    try:
        assert init_protected_type("owns its init")(Base) is Base
        assert protected_type_reason(Child()) == "owns its init"
        assert protected_type_reason(nn.Linear(2, 2)) is None
    finally:
        _PROTECTED_TYPES.pop(Base, None)
    with pytest.raises(ValueError, match="non-empty reason"):
        init_protected_type(" ")
    with pytest.raises(TypeError, match=r"not an nn\.Module subclass"):
        init_protected_type("x")(int)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "path",
    [
        "spectramr.models.generators.vae_generator.VAEEncoder",
        "spectramr.models.generators.mamba_unet.MambaLayer2D",
        "spectramr.models.generators.dummy_generator.DummyGenerator",
        "spectramr.models.gans.swin_transformer_kan.KANFeedForward",
        "spectramr.models.vae.wavelet_kan_encoder.WaveletKANEncoder",
        "spectramr.models.specialized.fusion_2d_sr_bundle.ConcatFusionBlock",
    ],
)
def test_every_known_lazy_builder_declares_itself(path: str) -> None:
    import importlib

    from spectramr.models.initialization.protection import lazy_layer_reason

    module, name = path.rsplit(".", 1)
    cls = getattr(importlib.import_module(module), name)
    assert lazy_layer_reason(object.__new__(cls)) is not None
