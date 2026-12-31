"""Which public options of the library's patient and scanner twin this package's own code can set."""

from __future__ import annotations

import ast
import re
import typing
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import NamedTuple

from pydantic import BaseModel

#: The twin's modules of ``spectramr_io``; ``*_entries`` are the bindings of their kernels. A module that
#: imports one of them is the twin's too, whatever its name.
_TWIN = re.compile(
    r"(patient|scanner|vessel|blood|flow|velocity|volume_flow|phase_contrast|saturation|tissue"
    r"|functional|lesion|tumour|growth|heterogeneous|measured|sequence|digitiser|pulseq|pool"
    r"|cine|heart|rhythm|running|repetition)"
    r"(?!.*_entries$)"
)
_IMPORT = re.compile(r"^\s*from spectramr_io\.(\w+) import", re.MULTILINE)


class Sources(NamedTuple):
    """What this package's code says: the names it uses, its calls by name, and the keys it can hand on in
    a ``**mapping``."""

    named: set[str]
    calls: dict[str, list[ast.Call]]
    keys: set[str]
    #: What ``dataclasses.replace`` sets, on a value made elsewhere.
    replaced: set[str]


def public_options(package: Path) -> dict[str, list[str]]:
    """``module.name`` of every public function and class of the twin to its options."""
    out = {}
    for path in sorted(package.glob("*.py")):
        text = path.read_text()
        built_on_it = any(map(_TWIN.match, _IMPORT.findall(text)))
        if not _TWIN.match(path.stem) and (not built_on_it or path.stem.endswith(("_entries", "__"))):
            continue
        body = ast.parse(text).body
        listed: list[str] = []
        for node in body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "__all__":
                listed = ast.literal_eval(node.value)
        for node in body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in listed:
                out[f"{path.stem}.{node.name}"] = list(_options(node))
    return out


def _options(node: ast.ClassDef | ast.FunctionDef) -> Iterator[str]:
    if isinstance(node, ast.FunctionDef):
        args = node.args
        yield from (a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs))
        return
    for row in node.body:
        target = row.target if isinstance(row, ast.AnnAssign) else None
        if isinstance(target, ast.Name) and not target.id.startswith("_"):
            yield target.id


def read_sources(texts: Iterable[str], fields: Iterable[str] = ()) -> Sources:
    named, calls, keys, replaced = set(), defaultdict(list), set(fields), set()
    for node in (node for text in texts for node in ast.walk(ast.parse(text))):
        if isinstance(node, ast.Attribute):
            named.add(node.attr)
        elif isinstance(node, ast.ImportFrom) and str(node.module).startswith("spectramr_io"):
            named |= {alias.name for alias in node.names}
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            named.add(node.value)  # ``part(knob, module, ("function",))`` asks by its name
        elif isinstance(node, ast.Dict):
            keys |= {k.value for k in node.keys if isinstance(k, ast.Constant)}
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            keys.add(node.slice.value)
        elif isinstance(node, ast.Call):
            if _name(node.func) == "partial" and node.args:
                node = ast.Call(node.args[0], node.args[1:], node.keywords)
            elif _name(node.func) == "dict":
                keys |= {k.arg for k in node.keywords}
            elif _name(node.func) in ("replace", "_replace"):
                variable = [k for k in node.keywords if not isinstance(k.value, ast.Constant)]
                replaced |= {k.arg for k in variable if k.arg}
            calls[_name(node.func)].append(node)
    return Sources(named, calls, keys, replaced)


def _name(node: ast.AST) -> str:
    return getattr(node, "attr", getattr(node, "id", ""))


def config_fields(model: type[BaseModel]) -> set[str]:
    """The names of every field of ``model`` and of the models in it."""
    out: set[str] = set()
    todo, seen = [model], set()
    while todo:
        if (row := todo.pop()) in seen:
            continue
        seen.add(row)
        out |= set(row.model_fields)
        kinds = [field.annotation for field in row.model_fields.values()]
        while kinds:
            kind = kinds.pop()
            kinds.extend(typing.get_args(kind))
            if isinstance(kind, type) and issubclass(kind, BaseModel):
                todo.append(kind)
    return out


def unreached(library: dict[str, list[str]], code: Sources) -> list[str]:
    """``module.name`` that no code names, and ``module.name.option`` that no call sets to anything
    but a constant. A function handed on uncalled, or called with a ``**mapping``, is taken to get
    every key that the code or the config schema spells."""
    out = []
    for where, options in library.items():
        name = where.split(".")[1]
        if name not in code.named:
            out.append(where)
            continue
        calls = code.calls.get(name, [])
        for place, option in enumerate(options):
            spelt = option in code.keys
            if (spelt and not calls) or (name[0].isupper() and option in code.replaced):
                continue
            if not any(_sets(call, place, option, spelt) for call in calls):
                out.append(f"{where}.{option}")
    return out


def _sets(call: ast.Call, place: int, option: str, spelt: bool) -> bool:
    given = [k.value for k in call.keywords if k.arg == option]
    before = call.args[: place + 1]
    starred = any(isinstance(arg, ast.Starred) for arg in before)
    if len(before) > place and not starred:
        given.append(before[place])
    if given:  # a mapping beside it cannot hold it too
        return any(not isinstance(value, ast.Constant) for value in given)
    return spelt and (starred or any(k.arg is None for k in call.keywords))
