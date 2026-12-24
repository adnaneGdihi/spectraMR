"""``model_constructor_schema``: named parameters, ``**kwargs`` and strictness of a model_type."""

from __future__ import annotations

import pytest

import spectramr.models.registry as registry_mod
from spectramr.models.constructor_schema import (
    Declaration,
    declaration,
    mapped_param_name,
    model_constructor_schema,
    read_schema,
)


class _Strict:
    def __init__(self, depth: int = 4, *, width: int = 8) -> None:
        pass


class _VarKwargs:
    def __init__(self, depth: int = 4, **kwargs: object) -> None:
        pass


class _Inherits(_Strict):
    pass


class _NoInit:
    pass


def _schema(monkeypatch: pytest.MonkeyPatch, cls: type):
    monkeypatch.setattr(registry_mod, "get_model_class", lambda name: cls)
    return model_constructor_schema("fake")


def test_a_strict_class_names_its_parameters(monkeypatch) -> None:
    schema = _schema(monkeypatch, _Strict)
    assert schema.params == {"depth", "width"} and schema.strict and not schema.accepts_var_kwargs
    assert schema.declares("depth") and not schema.declares("time_dim")
    assert schema.source.endswith("test_constructor_schema.py:" + schema.source.rsplit(":", 1)[1])


def test_a_var_kwargs_class_is_not_strict(monkeypatch) -> None:
    schema = _schema(monkeypatch, _VarKwargs)
    assert schema.accepts_var_kwargs and not schema.strict and schema.params == {"depth"}


def test_the_owner_is_read_from_the_mro(monkeypatch) -> None:
    assert _schema(monkeypatch, _Inherits).owner == "_Strict"


def test_a_class_without_an_owned_init_declares_no_contract(monkeypatch) -> None:
    schema = _schema(monkeypatch, _NoInit)
    assert not schema.strict and schema.params == frozenset()


def test_an_unregistered_model_raises() -> None:
    with pytest.raises(ValueError, match="not found in registry"):
        model_constructor_schema("no_such_model_type")


@pytest.mark.parametrize(
    ("cls", "name", "want"),
    [
        (_Strict, "depth", Declaration.NAMED),
        (_Strict, "time_dim", Declaration.UNDECLARED),
        (_Strict, None, Declaration.UNDECLARED),
        (_VarKwargs, "depth", Declaration.NAMED),
        (_VarKwargs, "time_dim", Declaration.SWALLOWED),
        (_VarKwargs, None, Declaration.UNDECLARED),
        (_NoInit, "anything", Declaration.READ),
    ],
)
def test_the_schema_reads_a_name_as_declared_swallowed_or_undeclared(
    monkeypatch, cls, name, want
) -> None:
    assert read_schema(_schema(monkeypatch, cls), name) is want


def test_a_key_read_out_of_kwargs_by_literal_is_declared(monkeypatch) -> None:
    class _Reads:
        def __init__(self, depth: int = 4, **kwargs: object) -> None:
            self.t = kwargs.pop("time_dim", None)

    schema = _schema(monkeypatch, _Reads)
    assert read_schema(schema, "time_dim") is Declaration.READ
    assert read_schema(schema, "other") is Declaration.SWALLOWED


def test_the_declaration_follows_the_parameter_mapper(monkeypatch) -> None:
    """A key the mapper drops is undeclared whatever the class takes."""
    from spectramr.models.factories import model_factory

    class _Mapper:
        def map_generator_params(self, model_type, **kw):
            return {("depth" if k == "layers" else k): v for k, v in kw.items() if k != "gone"}

    creator = type(
        "C",
        (),
        {"parameter_mapper": _Mapper(), "bound_generator_class": lambda self, t: None},
    )()
    monkeypatch.setattr(model_factory, "get_model_factory", lambda: type("F", (), {"model_creator": creator})())
    monkeypatch.setattr(registry_mod, "get_model_class", lambda name: _VarKwargs)
    assert mapped_param_name("fake", "layers") == "depth" and mapped_param_name("fake", "gone") is None
    assert declaration("fake", "layers") is Declaration.NAMED
    assert declaration("fake", "gone") is Declaration.UNDECLARED
    assert declaration("fake", "other") is Declaration.SWALLOWED
