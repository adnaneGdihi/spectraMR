"""Planted mutants for construct/model_kwarg_acceptance: one per route of the law set.

``MODEL`` holds the Bend model mutations (constitution Article 16), each named with the law
that alone rejects it. ``PYTHON`` holds the Python mutants: ``(module, function, old, new)``
recompiled by ``bend_toolchain.plant`` and monkeypatched in; each must change a verdict.
"""

from __future__ import annotations

import importlib
from typing import Any

from bend_toolchain import plant

from spectramr.infrastructure.builders import model_field_judge as field_judge
from spectramr.infrastructure.builders import model_kwarg_claims as claims
from spectramr.infrastructure.builders import model_kwarg_relocations as judge
from spectramr.infrastructure.builders import model_kwarg_snapshot_lift as lift
from spectramr.models import child_slots

LAW_SET = "construct/model_kwarg_acceptance"

_LIFT_MOVED = "def lift_moved(+x: Bool) -> Out:\n  match x:\n    case True{}:\n      Raised{}\n    case False{}:\n"
_LIFT_RESPELLED = "def lift_respelled(+x: Bool) -> Out:\n  match x:\n    case True{}:\n"
_SNAP_SCHEMA = (
    "def snap_schema(+d: Decl) -> Out:\n  match d:\n    case DeclaredParam{}:\n      Kept{}\n"
)
_SNAP_CHILD = "    case DeclaredParam{}:\n      Kept{}\n    case SwallowedParam{}:\n      Kept{}\n    case UndeclaredParam{}:\n      Raised{}"
_JUDGE_TOP = "def judge_top(+rec: Rec, +cl: Claim, +p: Decl) -> Out:\n  match cl:\n    case Contradicted{}:\n"
_SNAP_COPY = "def snap_copy(+x: Bool) -> Out:\n  match x:\n    case True{}:\n"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route.
MODEL: dict[str, tuple[str, str, str]] = {
    "undeclared_key_accepted": (
        "accepted_iff_declared",
        "    case UndeclaredParam{}:\n      Refused{TargetSchema{}}",
        "    case UndeclaredParam{}:\n      Accepted{}",
    ),
    "declared_key_refused": (
        "accepted_iff_declared",
        "    case DeclaredParam{}:\n      Accepted{}",
        "    case DeclaredParam{}:\n      Refused{TargetSchema{}}",
    ),
    "swallowed_key_accepted_silently": (
        "swallowed_is_unverified",
        "    case SwallowedParam{}:\n      Unverified{}",
        "    case SwallowedParam{}:\n      Accepted{}",
    ),
    "child_param_judged_against_parent": (
        "child_judged_by_its_own_schema",
        "    case ChildParam{}:\n      schema(c)",
        "    case ChildParam{}:\n      schema(p)",
    ),
    "forced_param_accepted": (
        "forced_param_names_the_slot",
        "    case ForcedParam{}:\n      Refused{ParentSlot{}}",
        "    case ForcedParam{}:\n      Accepted{}",
    ),
    "respelled_relocation_ignored": (
        "relocation_names_the_new_home",
        "    case RespelledRec{}:\n      Refused{NewHome{}}",
        "    case RespelledRec{}:\n      owned(cl, p)",
    ),
    "moved_relocation_ignored": (
        "relocation_names_the_new_home",
        "    case MovedRec{}:\n      Refused{NewHome{}}",
        "    case MovedRec{}:\n      owned(cl, p)",
    ),
    "unbuilt_relocation_ignored": (
        "relocation_names_the_new_home",
        "    case UnbuiltRec{}:\n      Refused{NewHome{}}",
        "    case UnbuiltRec{}:\n      owned(cl, p)",
    ),
    "contradiction_ignored": (
        "contradiction_names_the_field",
        _JUDGE_TOP + "      Refused{OwnerBlock{}}",
        _JUDGE_TOP + "      relocated(rec, Unclaimed{}, p)",
    ),
    "relocation_outranks_contradiction": (
        "contradiction_names_the_field",
        _JUDGE_TOP + "      Refused{OwnerBlock{}}",
        _JUDGE_TOP + "      relocated(rec, Claimed{}, p)",
    ),
    "contradicted_key_dropped_in_snapshot": (
        "carve_out_is_snapshot_only",
        "    case Contradicted{}:\n      Raised{}",
        "    case Contradicted{}:\n      Dropped{True{}}",
    ),
    "owner_ignored": (
        "owner_claims_before_the_schema",
        "    case Claimed{}:\n      Refused{OwnerBlock{}}",
        "    case Claimed{}:\n      schema(p)",
    ),
    "carve_out_applied_to_authored_yaml": (
        "carve_out_is_snapshot_only",
        "        case Authored{}:\n          judge(sc, rec, cl, p, c)",
        "        case Authored{}:\n          snap(sc, rec, cl, p, c, x)",
    ),
    "carve_out_reaches_child_params": (
        "carve_out_is_snapshot_only",
        _SNAP_CHILD,
        _SNAP_CHILD.replace("      Raised{}", "      Dropped{True{}}"),
    ),
    "claimed_key_dropped_in_snapshot": (
        "carve_out_is_snapshot_only",
        "    case Claimed{}:\n      Raised{}",
        "    case Claimed{}:\n      Dropped{True{}}",
    ),
    "moved_key_lifted_without_warning": (
        "lifts_are_warned",
        _LIFT_MOVED + "      Lifted{True{}}",
        _LIFT_MOVED + "      Lifted{False{}}",
    ),
    "conflicting_respelling_lifted": (
        "lifts_are_warned",
        _LIFT_RESPELLED + "      Raised{}",
        _LIFT_RESPELLED + "      Lifted{True{}}",
    ),
    "unbuilt_key_lifted": (
        "lifts_are_warned",
        "    case UnbuiltRec{}:\n      Raised{}",
        "    case UnbuiltRec{}:\n      Lifted{True{}}",
    ),
    "differing_copy_dropped": (
        "equal_copy_dropped_quietly",
        _SNAP_COPY + "      Raised{}",
        _SNAP_COPY + "      Dropped{False{}}",
    ),
    "accepted_key_dropped_in_snapshot": (
        "snapshot_keeps_what_the_build_accepts",
        _SNAP_SCHEMA + "    case SwallowedParam{}:\n      Kept{}",
        _SNAP_SCHEMA + "    case SwallowedParam{}:\n      Dropped{True{}}",
    ),
    "forced_copy_kept": (
        "model_is_spec",
        "    case ForcedParam{}:\n      snap_copy(x)",
        "    case ForcedParam{}:\n      Kept{}",
    ),
}  # fmt: skip

_STRIPPED = "return Judgement(KwargClass.STRIPPED, fate, message, True)"
_DECLARED = "    return Judgement(KwargClass.DECLARED, Fate(FateKind.DELIVERED, name))"
_SWALLOWED = "return Judgement(KwargClass.SWALLOWED, Fate(FateKind.DELIVERED, name, why))"
_RECORD = "rec = record_for(key, value, schema, model_type, backbone)"
_RELOCATED = f"    {_RECORD}\n    if rec is not None and rec.kind in"
_MOVED = '        lifted.append(f"`{key}` -> `{rec.canonical}` (moved {rec.since})")'
_UNBUILT = '        if rec.kind == "unbuilt":\n            raise ValueError(f"{path}: {judgement.message}")\n'

#: name -> (module, function, old, new): one source edit of the live code per route.
PYTHON = {
    "undeclared_key_accepted": (judge, "_classify", _STRIPPED, "return Judgement(KwargClass.DECLARED, fate)"),
    "declared_key_refused": (judge, "_classify", _DECLARED, "    return Judgement(KwargClass.STRIPPED, Fate(FateKind.DELIVERED), '', True)"),
    "swallowed_key_accepted_silently": (judge, "_classify", _SWALLOWED, _SWALLOWED.replace("SWALLOWED", "DECLARED")),
    "relocation_ignored": (judge, "_classify", _RELOCATED, _RELOCATED.replace(_RECORD, "rec = None")),
    "carve_out_applied_to_authored_yaml": (judge, "_classify", _STRIPPED, _STRIPPED.replace("True)", "False)")),
    "field_contradiction_ignored": (field_judge, "judge_model_field_contradictions", "        if field_value is None or field_value == declared[key]:", "        if True:"),
    "ssot_owner_ignored": (claims, "_resolver_step", "    if claims.ssot_owner is not None:", "    if False:"),
    "child_param_judged_against_parent": (child_slots, "child_node_findings", "    schema = registry.schema(parsed.type)\n", "    from spectramr.models.constructor_schema import class_constructor_schema\n    schema = class_constructor_schema(owner)\n"),
    "forced_param_accepted": (child_slots, "child_node_findings", "        if key in spec.forced:", "        if False:"),
    "moved_key_lifted_without_warning": (lift, "relocate_snapshot_model_kwargs", _MOVED, "        pass"),
    "differing_copy_dropped": (lift, "relocate_snapshot_model_kwargs", "            if owner != value:", "            if False:"),
    "unbuilt_key_lifted": (lift, "relocate_snapshot_model_kwargs", _UNBUILT, ""),
}  # fmt: skip

#: Where each planted function is read from at call time, beside its own module.
ALSO_PATCH = {"child_node_findings": ("spectramr.infrastructure.builders.child_node_judge",)}


def apply_python_mutant(monkeypatch: Any, name: str) -> None:
    """Plant ``PYTHON[name]`` and patch it into its module and every module that reads it."""
    module, fn, old, new = PYTHON[name]
    import model_kwarg_acceptance_cases as cases

    cases.named_cases()  # freeze the pristine facts before the mutant can change them
    planted = plant(module, old, new, fn)
    # The live module's own classes and helpers, so the judge's enums stay one identity.
    planted.__globals__.update({k: v for k, v in vars(module).items() if k != fn})
    monkeypatch.setattr(module, fn, planted)
    for other in ALSO_PATCH.get(fn, ()):
        monkeypatch.setattr(importlib.import_module(other), fn, planted)
