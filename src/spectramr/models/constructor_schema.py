"""Which constructor parameters a registered model declares, and whether it takes ``**kwargs``.

One reading of ``core.component_signature.signature_contract`` for a ``model_type``: the
judge of ``model.model_kwargs`` keys, the census and the probes ask it instead of
re-inspecting ``__init__``.
"""

from __future__ import annotations

import ast
import enum
import inspect
import textwrap
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ConstructorSchema",
    "Declaration",
    "class_constructor_schema",
    "declaration",
    "mapped_param_name",
    "model_constructor_schema",
    "params_model_schema",
    "read_schema",
]


@dataclass(frozen=True, slots=True)
class ConstructorSchema:
    """The constructor contract of one ``model_type``.

    ``strict`` is a class that owns an ``__init__`` without ``**kwargs``: the factory strips
    every key outside ``params``. A class with ``**kwargs`` swallows them; one with no owned
    ``__init__`` declares no contract and takes every key as it is.
    """

    model_type: str
    cls: type
    params: frozenset[str]
    accepts_var_kwargs: bool
    strict: bool
    owner: str
    source: str
    #: ``**kwargs`` is named in the body (read, forwarded, ``locals()``): such a class is not filterable.
    uses_var_kwargs: bool = False
    #: Keys the body reads from ``**kwargs`` by string literal: declared in effect, not swallowed.
    read_keys: frozenset[str] = frozenset()
    #: A ``**kwargs`` class that names its closed key set (``kwargs_params`` fields): any other key is refused.
    closed: bool = False

    def declares(self, name: str) -> bool:
        """Whether ``name`` is a named ``__init__`` parameter."""
        return name in self.params


def _source(cls: type, owner: str) -> str:
    """``spectramr/...py:line`` of the owned ``__init__``; empty when it has no source."""
    from spectramr.core.component_signature import owned_init

    klass = owned_init(cls)
    if klass is None:
        return ""
    try:
        path = inspect.getsourcefile(klass.__dict__["__init__"]) or ""
        line = inspect.getsourcelines(klass.__dict__["__init__"])[1]
    except (OSError, TypeError, KeyError):
        return ""
    parts = Path(path).parts
    rel = "/".join(parts[parts.index("spectramr") :]) if "spectramr" in parts else path
    return f"{rel}:{line}"


def _var_kwargs_facts(cls: type) -> tuple[bool, frozenset[str]]:
    """``(uses, read_keys)`` of the owned ``__init__``'s ``**kwargs``, from one AST pass.

    ``uses``: the name appears in the body (read, forwarded, ``locals()``); conservative when
    the source is unreadable. ``read_keys``: strings read by literal or through a table.
    """
    from spectramr.core.component_signature import owned_init
    from spectramr.models.kwarg_reads import literal_reads, table_driven_reads

    owner = owned_init(cls)
    if owner is None:
        return False, frozenset()
    func = owner.__dict__["__init__"]
    try:
        node = ast.parse(textwrap.dedent(inspect.getsource(func))).body[0]
    except (OSError, TypeError, SyntaxError, IndexError):
        return True, frozenset()
    if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) or node.args.kwarg is None:
        return False, frozenset()
    name = node.args.kwarg.arg
    escapes = {"locals", "vars", "globals", "eval", "exec"}
    uses = any(
        isinstance(sub, ast.Name) and (sub.id == name or sub.id in escapes)
        for stmt in node.body
        for sub in ast.walk(stmt)
    )
    reads = literal_reads(node, name)
    try:
        module_tree = ast.parse(inspect.getsource(inspect.getmodule(func)))
        reads |= table_driven_reads(module_tree, scope=node, receiver=name)
    except (OSError, TypeError, SyntaxError):
        pass
    return uses, frozenset(reads)


def class_constructor_schema(cls: type, model_type: str = "") -> ConstructorSchema:
    """The schema of ``cls`` itself, for sites that hold a class rather than a registry name."""
    from spectramr.core.component_signature import signature_contract

    contract = signature_contract(cls)
    uses, read_keys = _var_kwargs_facts(cls) if contract.accepts_var_kwargs else (False, frozenset())
    kwargs_params = getattr(cls, "kwargs_params", None) if contract.accepts_var_kwargs else None
    if kwargs_params is not None:
        read_keys = read_keys | frozenset(kwargs_params.model_fields)
    return ConstructorSchema(
        model_type=model_type,
        cls=cls,
        params=contract.accepted,
        accepts_var_kwargs=contract.accepts_var_kwargs,
        strict=bool(contract.owner) and not contract.accepts_var_kwargs,
        owner=contract.owner,
        source=_source(cls, contract.owner),
        uses_var_kwargs=uses,
        read_keys=read_keys,
        closed=kwargs_params is not None,
    )


def params_model_schema(type_: str, params: type) -> ConstructorSchema:
    """The schema of a child whose declared params are the fields of a pydantic model.

    Strict: a key outside the fields is refused, which is the params model's own rule.
    """
    return ConstructorSchema(
        model_type=type_,
        cls=params,
        params=frozenset(params.model_fields),
        accepts_var_kwargs=False,
        strict=True,
        owner=params.__name__,
        source="",
    )


def model_constructor_schema(model_type: str) -> ConstructorSchema:
    """The schema of the class the factory builds for ``model_type``: its explicit binding, else the registered class.

    Raises:
        ValueError: When ``model_type`` is not registered.
    """
    from spectramr.models.factories.model_factory import get_model_factory
    from spectramr.models.registry import get_model_class

    built = get_model_factory().model_creator.bound_generator_class(model_type)
    return class_constructor_schema(built or get_model_class(model_type), model_type)


class Declaration(enum.StrEnum):
    """How a constructor schema reads one parameter name.

    NAMED: an ``__init__`` parameter. READ: read out of ``**kwargs`` by literal, or taken by a
    class with no owned ``__init__``. SWALLOWED: taken by ``**kwargs`` and named nowhere.
    UNDECLARED: the constructor does not take it.
    """

    NAMED = "named"
    READ = "read"
    SWALLOWED = "swallowed"
    UNDECLARED = "undeclared"


def read_schema(schema: ConstructorSchema, name: str | None) -> Declaration:
    """The schema's reading of ``name``; ``None`` is a key the ParameterMapper dropped."""
    if name is None:
        return Declaration.UNDECLARED
    if schema.declares(name):
        return Declaration.NAMED
    if name in schema.read_keys or not (schema.owner or schema.accepts_var_kwargs):
        return Declaration.READ
    swallows = schema.accepts_var_kwargs and not schema.closed
    return Declaration.SWALLOWED if swallows else Declaration.UNDECLARED


def _parameter_mapper() -> object:
    from spectramr.models.factories.model_factory import get_model_factory

    return get_model_factory().model_creator.parameter_mapper


def mapped_param_name(model_type: str, key: str) -> str | None:
    """The constructor parameter ``key`` becomes under ``model_type``'s ParameterMapper, or
    ``None`` when the mapper drops it."""
    sentinel = object()
    mapped = _parameter_mapper().map_generator_params(model_type, **{key: sentinel})
    return next((name for name, value in mapped.items() if value is sentinel), None)


def declaration(model_type: str, key: str) -> Declaration:
    """How ``model_type``'s constructor reads the declared key ``key``: the one reading of
    "declared", after the ParameterMapper has renamed it."""
    return read_schema(model_constructor_schema(model_type), mapped_param_name(model_type, key))
