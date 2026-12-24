"""Schema facts and parser for ``templates/v1.0_reference.yaml``.

One owner for two readers: the contract test, which fails when the template
and the schema disagree, and ``scripts/maintenance/sync_reference_template_options.py``,
which rewrites the template so they agree. The parser is written to one
convention: a commented key is ``# `` followed by the exact line it would be
live, and the comment marker contributes no depth.
"""

from __future__ import annotations

import ast
import enum
import re
import types
import typing
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel
from pydantic_core import PydanticUndefined

from spectramr.config.schemas.introspection import nested_models

TEMPLATE = Path(__file__).resolve().parent / "templates" / "v1.0_reference.yaml"

#: The facts recorded per dotted path (schema side or template side).
Facts = dict[str, Any]

# Indentation may sit on either side of the comment marker; both spellings are
# in the file. `- ` starts a sequence item, whose keys are two columns right.
KEY = re.compile(r"^( *)((?:# ?)?)( *)(- )?([a-z_][a-z0-9_]*) *:(.*)$")
OPT = re.compile(r"#\s*options:\s*(.*)$")
CONT = re.compile(r"^\s*#\s{2,}(\S.*)$")


# --------------------------------------------------------------------------
# schema introspection
# --------------------------------------------------------------------------
def leaves(ann: Any) -> Iterator[Any]:
    """Concrete members of a possibly-Optional/Union annotation."""
    if typing.get_origin(ann) in (typing.Union, types.UnionType):
        for arg in typing.get_args(ann):
            if arg is not type(None):
                yield from leaves(arg)
    else:
        yield ann


def choices(ann: Any) -> list[Any] | None:
    """The allowed values of an Enum/Literal annotation, else None.

    A plain ``bool`` is deliberately NOT constrained: '# options: true, false'
    is noise, and counting bools inflates the surface roughly six-fold.
    """
    vals: list[Any] = []
    kinds: set[str] = set()
    for leaf in leaves(ann):
        if typing.get_origin(leaf) is typing.Literal:
            args = typing.get_args(leaf)
            kinds.add("bool" if set(args) <= {True, False} else "real")
            if set(args) - {True, False}:
                vals.extend(args)
        elif isinstance(leaf, type) and issubclass(leaf, enum.Enum):
            kinds.add("real")
            vals.extend(m.value for m in leaf)
    return vals if "real" in kinds else None


def submodels(ann: Any) -> Iterator[type[BaseModel]]:
    """Every model this annotation can resolve to.

    Delegated to the SSOT. The hand-rolled version here unwrapped two levels,
    which covered `X`, `X | None` and `list[X]` -- every field in the tree until
    `training.diffusion` became a discriminated union. Its annotation is
    `Optional[Annotated[A | B | ..., FieldInfo(discriminator=...)]]`, three deep,
    so this yielded nothing and `test_no_phantom_keys` reported all ten
    documented `training.diffusion.*` keys as having no schema field behind
    them -- a confident, specific, entirely wrong list.
    """
    yield from nested_models(ann)


def walk(
    model: type[BaseModel],
    prefix: str = "",
    depth: int = 0,
    seen: frozenset[type[BaseModel]] = frozenset(),
) -> Iterator[tuple[str, Facts]]:
    if depth > 12 or model in seen:
        return
    seen = seen | {model}
    for name, field in model.model_fields.items():
        path = f"{prefix}{name}"
        yield (
            path,
            {
                "choices": choices(field.annotation),
                "optional": typing.get_origin(field.annotation) in (typing.Union, types.UnionType)
                and type(None) in typing.get_args(field.annotation),
                "is_dict": str(field.annotation).startswith("dict["),
                "is_list": any(
                    typing.get_origin(leaf) in (list, tuple) for leaf in leaves(field.annotation)
                ),
                "default": None if field.default is PydanticUndefined else field.default,
                # the alias is the key YAML is allowed to use
                "alias": (
                    f"{prefix}{field.validation_alias}"
                    if isinstance(field.validation_alias, str)
                    else None
                ),
            },
        )
        for sub in submodels(field.annotation):
            yield from walk(sub, f"{path}.", depth + 1, seen)


def build_schema() -> dict[str, Facts]:
    """Dotted path -> field facts, including alias spellings.

    Paths are MERGED, not overwritten. A discriminated union yields the same
    dotted path once per variant -- `training.diffusion.type` arrives eight
    times, each carrying that variant's single-member `Literal` -- and the
    documented vocabulary is every tag the discriminator accepts.
    """
    from spectramr.config.settings import TrainingSettings

    out: dict[str, Facts] = {}
    for path, info in walk(TrainingSettings):
        existing = out.get(path)
        if existing is None:
            out[path] = info
            continue
        if existing.get("choices") and info.get("choices"):
            merged = list(existing["choices"])
            merged += [c for c in info["choices"] if c not in merged]
            existing["choices"] = merged
        elif info.get("choices"):
            existing["choices"] = info["choices"]
    for info in list(out.values()):
        if info["alias"]:
            out.setdefault(info["alias"], info)
    return out


# --------------------------------------------------------------------------
# template parsing
# --------------------------------------------------------------------------
def is_key(line: str) -> bool:
    """True for a real (live or commented) YAML key line.

    Prose inside a comment can look like one, in two different ways, and both
    occur in this file:

    * ``#   torch: adam, adamw, sgd`` sits under ``optimizer:`` and would
      register as a key named ``torch`` -- rejected because the value is not
      loadable as a single YAML node;
    * a wrapped sentence whose line break lands just before a colon
      (``# documentation: plain bool fields ...``) IS loadable, as a bare
      string -- rejected because a real value is a scalar, not a phrase.

    So the rule is: empty, or a value that both parses and is scalar-shaped
    (quoted, numeric, bool, null, a literal list/dict, or one bare token).
    """
    m = KEY.match(line)
    if not m or m.group(5) == "options":
        return False
    value = m.group(6).split("#")[0].strip()
    if not value:
        return True
    try:
        yaml.safe_load(value)
    except yaml.YAMLError:
        return False
    if value[0] in "'\"[{":
        return True
    return len(value.split()) == 1


def parse_template(lines: list[str]) -> dict[str, Facts]:
    """Dotted path -> {line, live, depth, options, options_span} for every declared key."""
    opt_at: dict[int, tuple[str, int, int]] = {}

    i = 0
    while i < len(lines):
        m = OPT.search(lines[i])
        if not m:
            i += 1
            continue
        text, j = m.group(1), i + 1
        # A continuation is a bare comment line -- never the next commented KEY.
        # '#   mae:' reads as an indented comment and would otherwise be
        # swallowed into the previous field's option list.
        while j < len(lines):
            cont = CONT.match(lines[j])
            if cont is None or OPT.search(lines[j]) or is_key(lines[j]):
                break
            text += " " + cont.group(1)
            j += 1
        target = i if is_key(lines[i]) else None
        if target is None:
            target = next((k for k in range(j, len(lines)) if is_key(lines[k])), None)
        if target is not None:
            opt_at[target] = (text, i, j)
        i = j

    stack: list[tuple[int, str]] = []
    out: dict[str, Facts] = {}
    for i, line in enumerate(lines):
        m = KEY.match(line)
        if not m or line.lstrip().startswith("# =") or not is_key(line):
            continue
        indent, hashed, indent2, dash, name, _ = m.groups()
        depth = len(indent) + len(indent2) + (2 if dash else 0)
        while stack and stack[-1][0] >= depth:
            stack.pop()
        text, start, stop = opt_at.get(i, (None, None, None))
        out[".".join([s[1] for s in stack] + [name])] = {
            "line": i + 1,
            "live": not hashed,
            "depth": depth,
            "options": text,
            # [start, stop) of the option comment's own lines, for the sync script
            "options_span": None if start is None else (start, stop),
        }
        stack.append((depth, name))
    return out


def parse_values(text: str | None) -> list[Any] | None:
    """An option-comment body -> its values, or None when it is a pointer."""
    if text is None or "see " in text or "etc." in text:
        return None
    text = re.sub(r"\((?![^)]*\bor\b)[^)]*\)", "", text)  # drop parenthetical prose
    out: list[Any] = []
    for token in text.split(","):
        token = token.strip().rstrip(".")
        if not token or token.startswith("..."):
            continue
        if token in ("null", "None"):
            out.append(None)
            continue
        try:
            out.append(ast.literal_eval(token))
        except (ValueError, SyntaxError):
            return None
    return out


def constrained(schema: dict[str, Facts]) -> dict[str, Facts]:
    return {p: i for p, i in schema.items() if i["choices"]}
