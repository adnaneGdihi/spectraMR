"""Facts and Python verdicts for test_bend_model_kwarg_acceptance, on both entry points.

Each judged key becomes one Bend call ``M.decide(M.Facts{src, scope, rec, claim, parent,
child, conflict})`` with facts read from the code that survives kwargs step 5 (record_for,
settings_kwarg_claims, model_constructor_schema with the
ParameterMapper, the child registries and slot specs), and one Python verdict read from
judge_model_kwargs (authored) or relocate_snapshot_model_kwargs (snapshot). Verdicts are the
integer codes of ``OUT``; a negative code is a Python answer the model has no name for.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping
from typing import Any, NamedTuple

import yaml

from spectramr.config.schemas.child_node import backbone_scope
from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.builders import model_kwarg_relocations as judge_mod
from spectramr.infrastructure.builders import model_kwarg_snapshot_lift as lift_mod
from spectramr.infrastructure.builders.model_kwarg_claims import settings_kwarg_claims
from spectramr.infrastructure.builders.model_kwarg_relocation_record import targets
from spectramr.infrastructure.builders.model_kwarg_relocation_table import record_for
from spectramr.infrastructure.validation.plan_facts.model_kwargs import BEND_DECL, key_claim
from spectramr.models.child_registries import CHILD_REGISTRIES
from spectramr.models.child_slots import child_slots
from spectramr.models.constructor_schema import declaration as production_declaration
from spectramr.models.constructor_schema import model_constructor_schema, read_schema
from spectramr.models.registry import get_model_class
from tests.utils.minimal_settings import _FIXTURE_DIR

#: The Bend ``Out`` constructors, in code order.
OUT = (
    "M.Accepted{}",
    "M.Unverified{}",
    "M.Refused{M.NewHome{}}",
    "M.Refused{M.OwnerBlock{}}",
    "M.Refused{M.TargetSchema{}}",
    "M.Refused{M.ParentSlot{}}",
    "M.Kept{}",
    "M.Lifted{True{}}",
    "M.Lifted{False{}}",
    "M.Dropped{True{}}",
    "M.Dropped{False{}}",
    "M.Raised{}",
)
CODE = {name: i for i, name in enumerate(OUT)}
#: Every outcome but Lifted{False}, which only a mutant produces.
EVERY_ROUTE = set(range(len(OUT))) - {CODE["M.Lifted{False{}}"]}
_REC = {None: "NoRecord", "ssot-copy": "SsotCopy", "moved": "MovedRec", "renamed": "RespelledRec"}
_REC |= {"child": "RespelledRec", "unbuilt": "UnbuiltRec"}
_HOME = ("moved", "renamed", "child", "unbuilt")


class Case(NamedTuple):
    """One judged key on one surface: the Bend call and the Python verdict."""

    where: str
    key: str
    call: str
    python: int


def settings_for(model_type: str, kwargs: Mapping[str, Any], *, dc: bool = False, **model: Any):
    """The reconstruction fixture with ``model`` replaced; ``dc`` enables physics DC."""
    base = yaml.safe_load((_FIXTURE_DIR / "reconstruction.yaml").read_text())
    base["model"] = {"model_type": model_type, "in_channels": 1, "out_channels": 1}
    base["model"] |= {"model_kwargs": dict(kwargs), **model}
    if dc:
        base["physics"]["data_consistency"] = {"enabled": True, "method": "hard"}
    return TrainingSettings.settings_from_dict(base)


def _read(schema: Any, name: str | None) -> str:
    return BEND_DECL[read_schema(schema, name)]


def declaration(model_type: str, key: str) -> str:
    """How ``model_type``'s constructor schema reads ``key`` once the ParameterMapper has run."""
    return BEND_DECL[production_declaration(model_type, key)]


def _path(tree: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        tree = tree.get(part) if isinstance(tree, Mapping) else getattr(tree, part, None)
    return tree


def _conflict(rec: Any, key: str, value: Any, settings: Any, declared: dict) -> bool:
    """Whether a snapshot's lift of ``key`` meets another value already at its target."""
    if rec is None or rec.kind == "unbuilt":
        return False
    if rec.kind == "ssot-copy":
        return _path(settings, str(rec.canonical)) != value
    if rec.kind == "moved":
        return _path(declared, str(rec.canonical)) is not None
    kept = {k: v for k, v in declared["model"]["model_kwargs"].items() if k != key}
    if rec.kind == "renamed":
        return kept.get(str(rec.canonical), value) != value
    for target in targets(rec):
        slot, _, rest = target.partition(".")
        node = kept.get(slot)
        held = node if not rest or not isinstance(node, Mapping) else _path(node, rest)
        if held is not None and held != value:
            return True
    return False


def _child_facts(model_type: str, kwargs: Mapping[str, Any], key: str) -> tuple[str, str] | None:
    """``(parent, child)`` declarations of a dotted child-param key; None for a node-level key."""
    *slots, param = key.split(".params.")
    if not slots or "." in param:
        return None
    owner, node = model_type, None
    params: Mapping[str, Any] = kwargs
    for slot in slots:
        node, spec = params[slot], child_slots(get_model_class(owner))[slot]
        owner_type, owner = owner, node["type"]
        params = node.get("params") or {}
    if param in spec.forced:
        child = "ForcedParam"
    else:
        child = _read(CHILD_REGISTRIES[spec.registry].schema(owner), param)
    return _read(model_constructor_schema(owner_type), param), child


def facts_call(src: str, settings: Any, key: str, kfacts: Mapping[str, Any]) -> str | None:
    """The Bend call for ``key``; None for a key the law set scopes out."""
    model_type = str(settings.model.model_type)
    kwargs = settings.model.model_kwargs or {}
    if "." in key:
        both = _child_facts(model_type, kwargs, key)
        if both is None:
            return None
        parent, child = both
        rec, claim, conflict = "NoRecord", "Unclaimed", False
    else:
        f = kfacts[key]
        assert f.refusal is None and f.folded_into is None, (model_type, key, f)
        value = kwargs[key]
        schema = model_constructor_schema(model_type)
        r = record_for(key, value, schema, model_type, backbone_scope(kwargs))
        rec = _REC[None if r is None else r.kind]
        claim = key_claim(settings, key, f, production_declaration(model_type, key))
        parent = child = declaration(model_type, key)
        declared = settings.model_dump(mode="json", exclude_unset=True)
        conflict = _conflict(r, key, value, settings, declared)
    fields = [src, "TopKey" if "." not in key else "ChildParam", rec, claim, parent, child]
    body = ", ".join(f"M.{f}{{}}" for f in fields)
    return f"M.decide(M.Facts{{{body}, {'True' if conflict else 'False'}{{}}}})"


def authored_code(settings: Any, key: str, j: Any) -> int:
    """The Bend code of the judge's verdict on ``key``."""
    kind = j.kind.value
    if kind in ("declared", "swallowed"):
        return CODE["M.Accepted{}" if kind == "declared" else "M.Unverified{}"]
    if kind == "stripped":
        return CODE["M.Refused{M.TargetSchema{}}" if j.misplaced else "M.Dropped{True{}}"]
    if kind != "refused" or not j.misplaced:
        return -2  # unjudged, or the constructor's own refusal: outside the law set
    if "." in key:
        return CODE[
            "M.Refused{M.ParentSlot{}}"
            if "(forced)" in j.message
            else "M.Refused{M.TargetSchema{}}"
        ]
    mt = str(settings.model.model_type)
    value = settings.model.model_kwargs[key]
    rec = record_for(
        key, value, model_constructor_schema(mt), mt, backbone_scope(settings.model.model_kwargs)
    )
    if j.fate.target == f"model.{key}" or rec is None or rec.kind not in _HOME:
        return CODE["M.Refused{M.OwnerBlock{}}"]
    names = {t.split(".")[0] if rec.kind == "child" else t for t in targets(rec)}
    named = any(n in j.message for n in names)
    return CODE["M.Refused{M.NewHome{}}"] if named else -3


class _Grab(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def snapshot_codes(settings: Any, keys: list[str], misplaced: set[str]) -> dict[str, int]:
    """The snapshot verdict of each of ``keys``; when the lift raises, only of the misplaced
    keys its message names (the others never reached a decision)."""
    declared = settings.model_dump(mode="json", exclude_unset=True)
    log, grab = logging.getLogger(lift_mod.__name__), _Grab()
    log.addHandler(grab)
    try:
        out = lift_mod.relocate_snapshot_model_kwargs(copy.deepcopy(declared), settings, "snap")
    except ValueError as exc:
        named = [k for k in keys if k in misplaced and k.split(".")[-1] in str(exc)]
        return dict.fromkeys(named, CODE["M.Raised{}"])
    finally:
        log.removeHandler(grab)
    kept, codes = out["model"].get("model_kwargs") or {}, {}
    for key in keys:
        top = key.split(".")[0]
        if top in kept and kept[top] == declared["model"]["model_kwargs"][top]:
            codes[key] = CODE["M.Kept{}"]
            continue
        base = copy.deepcopy(declared)
        base["model"]["model_kwargs"].pop(top)
        warned = any(f"`{top}`" in line for line in grab.lines)
        moved = out != base and "." not in key
        codes[key] = CODE[f"M.{'Lifted' if moved else 'Dropped'}{{{warned}{{}}}}"]
    return codes


#: The Bend call of each (surface, where, key), frozen the first time it is read so a planted
#: Python mutant changes only the verdict and the call Bend was asked about stays the same.
FROZEN_CALLS: dict[tuple[str, str, str], str | None] = {}


def _frozen(
    surface: str, where: str, settings: Any, key: str, kfacts: Mapping[str, Any]
) -> str | None:
    slot = (surface, where, key)
    if slot not in FROZEN_CALLS:
        FROZEN_CALLS[slot] = facts_call(surface, settings, key, kfacts)
    return FROZEN_CALLS[slot]


def cases_of(where: str, settings: Any, *, snapshot: bool = True) -> list[Case]:
    """Every judged key of ``settings`` the law set covers, on the authored surface and,
    when ``snapshot``, on the snapshot surface."""
    judged = judge_mod.judge_model_kwargs(settings)
    kfacts = settings_kwarg_claims(settings)
    out = []
    for key, j in sorted(judged.items()):
        call = _frozen("Authored", where, settings, key, kfacts)
        if call is not None:
            out.append(Case(where, key, call, authored_code(settings, key, j)))
    if snapshot:
        keys = [c.key for c in out]
        misplaced = {k for k, j in judged.items() if j.misplaced}
        for key, code in snapshot_codes(settings, keys, misplaced).items():
            call = _frozen("Snapshot", where, settings, key, kfacts)
            out.append(Case(where, key, call, code))
    return out
