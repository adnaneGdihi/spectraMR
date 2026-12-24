"""declared_constructor_kwargs: planted per class shape and per construction site."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest

from spectramr.models.constructor_filter import declared_constructor_kwargs
from spectramr.models.constructor_schema import class_constructor_schema


class Strict:
    def __init__(self, a: int = 0) -> None:
        self.a = a


class Unused:
    def __init__(self, a: int = 0, **kwargs: Any) -> None:
        self.a = a


class Reads:
    def __init__(self, a: int = 0, **kwargs: Any) -> None:
        self.b = kwargs.get("b")


class Forwards(Strict):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class NoInit:
    pass


BAG = {"a": 1, "b": 2}


@pytest.mark.parametrize("cls", [Strict, Unused])
def test_a_class_that_never_reads_extra_keys_gets_only_declared_ones(cls, caplog):
    with caplog.at_level(logging.WARNING):
        out = declared_constructor_kwargs(cls, BAG, site="here")
    assert out == {"a": 1}
    assert "here" in caplog.text and "b" in caplog.text


@pytest.mark.parametrize("cls", [Reads, Forwards, NoInit])
def test_a_class_that_reads_forwards_or_declares_nothing_is_passed_whole(cls):
    assert declared_constructor_kwargs(cls, BAG, site="here") == BAG


def test_the_usage_probe_distinguishes_unused_from_read_and_forwarded():
    assert not class_constructor_schema(Unused).uses_var_kwargs
    assert class_constructor_schema(Reads).uses_var_kwargs
    assert class_constructor_schema(Forwards).uses_var_kwargs


def test_the_distillation_teacher_gets_only_the_declared_subset(monkeypatch):
    import spectramr.models.generators.cross_attention_oracle as oracle
    from spectramr.infrastructure.training.strategies.distillation_strategy import _build_teacher

    seen: dict[str, Any] = {}

    class Teacher:
        def __init__(self, in_channels: int, out_channels: int, embed_dim: int = 1, **kwargs):
            seen.update(in_channels=in_channels, embed_dim=embed_dim)

    monkeypatch.setattr(oracle, "CrossAttentionOracleUNet", Teacher)
    cfg = SimpleNamespace(
        model=SimpleNamespace(
            in_channels=2, out_channels=2, model_kwargs={"embed_dim": 8, "student_only": 1}
        )
    )
    _build_teacher(cfg)
    assert seen == {"in_channels": 2, "embed_dim": 8}


def test_the_registered_model_helper_drops_an_undeclared_key():
    from spectramr.models.factories.model_factory import ModelFactory

    _, built = ModelFactory._create_registered_model(
        SimpleNamespace(),
        "encoder",
        "x",
        lambda _: True,
        lambda _: Strict,
        {"a": 3, "stray": 1},
    )
    assert built.a == 3
