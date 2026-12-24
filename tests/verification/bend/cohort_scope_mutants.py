"""Planted model mutations for declare/cohort_scope: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "declare/cohort_scope"

_MEMBER = """def member(form: Form, d: Decl, ds: Fact, mt: Fact) -> Bool:
  match form:
    case AsDict{}:
      declared(d)
    case AsObject{}:
      declared(d)
    case AsEnum{}:
      declared(d)
"""


def _member(dict_: str, obj: str, enum: str, helper: str = "") -> str:
    return (
        f"{helper}def member(form: Form, d: Decl, ds: Fact, mt: Fact) -> Bool:\n  match form:\n"
        f"    case AsDict{{}}:\n      {dict_}\n    case AsObject{{}}:\n      {obj}\n"
        f"    case AsEnum{{}}:\n      {enum}\n"
    )


def _same(expr: str) -> str:
    return _member(expr, expr, expr)


_DECL = "declared(d)"
_WRONG_HELPER = (
    "def declared_or_wrong(d: Decl) -> Bool:\n  match d:\n    case Declared{}:\n      True{}\n"
    "    case Wrong{}:\n      True{}\n    case NoKey{}:\n      False{}\n"
    "    case NoBlock{}:\n      False{}\n\n"
)
_REFUSES = "  both(member(form, d, ds, mt), declares(c, legacy, s))"
_WRONG_LOAD = "    case Wrong{}:\n      True{}\n    case NoKey{}:\n      False{}\n"
_UNDECLARED_LOAD = (
    "    case Wrong{}:\n      True{}\n    case NoKey{}:\n      False{}\n"
    "    case NoBlock{}:\n      False{}\n"
)
_BLOCK_FALSE = "    case NoBlock{}:\n      False{}\n"

_LAW_MEMBER = "member_iff_the_cohort_is_declared"
_LAW_MT = "the_model_type_does_not_matter"
_LAW_DS = "the_dataset_does_not_matter"
_LAW_FORM = "the_form_does_not_matter"
_LAW_GATE = "a_retired_metric_is_refused_only_for_a_member"
_LAW_BLIND = "the_refusal_ignores_the_model_type_and_dataset"
_LAW_LOAD = "a_declared_cohort_is_admitted_only_on_its_model_type"
_LAW_NONE = "no_declaration_is_admitted_whatever_the_model_type"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    # membership: the declaration decides, and nothing else does
    "old_rule_model_type_alone_decides": (_LAW_MEMBER, _MEMBER, _same("exact(mt)")),
    "declaration_dropped": (_LAW_MEMBER, _MEMBER, _same("True{}")),
    "model_type_alone_makes_a_member": (_LAW_MT, _MEMBER, _same(f"either({_DECL}, exact(mt))")),
    "model_type_is_also_required": (_LAW_MT, _MEMBER, _same(f"both({_DECL}, exact(mt))")),
    "dataset_alone_makes_a_member": (_LAW_DS, _MEMBER, _same(f"either({_DECL}, exact(ds))")),
    "dataset_is_also_required": (_LAW_DS, _MEMBER, _same(f"both({_DECL}, exact(ds))")),
    "a_near_miss_value_counts": (
        "a_wrong_value_is_not_a_member",
        "    case Wrong{}:\n      False{}\n    case NoKey{}:\n      False{}\n",
        "    case Wrong{}:\n      True{}\n    case NoKey{}:\n      False{}\n",
    ),
    "a_missing_key_counts": (
        "a_missing_declaration_is_not_a_member",
        "    case Wrong{}:\n      False{}\n    case NoKey{}:\n      False{}\n",
        "    case Wrong{}:\n      False{}\n    case NoKey{}:\n      True{}\n",
    ),
    "a_missing_block_counts": (
        "a_missing_declaration_is_not_a_member",
        f"    case NoKey{{}}:\n      False{{}}\n{_BLOCK_FALSE}\n# The cohort",
        "    case NoKey{}:\n      False{}\n    case NoBlock{}:\n      True{}\n\n# The cohort",
    ),
    "enum_leaf_not_unwrapped": (
        _LAW_FORM,
        "    case AsEnum{}:\n      declared(d)\n",
        "    case AsEnum{}:\n      False{}\n",
    ),
    "plain_object_form_not_read": (
        _LAW_FORM,
        "    case AsObject{}:\n      declared(d)\n",
        "    case AsObject{}:\n      False{}\n",
    ),
    "dict_form_not_read": (
        _LAW_FORM,
        "    case AsDict{}:\n      declared(d)\n",
        "    case AsDict{}:\n      False{}\n",
    ),
    "dict_form_accepts_a_near_miss": (
        _LAW_FORM,
        _MEMBER,
        _member("declared_or_wrong(d)", _DECL, _DECL, _WRONG_HELPER),
    ),
    # the retired-metric refusal: gated on the declared membership, nothing else
    "refusal_not_gated_on_membership": (_LAW_GATE, _REFUSES, "  declares(c, legacy, s)"),
    "refusal_gated_on_the_model_type_only": (
        _LAW_GATE,
        _REFUSES,
        "  both(exact(mt), declares(c, legacy, s))",
    ),
    "refusal_requires_the_model_type_too": (
        _LAW_BLIND,
        _REFUSES,
        "  both(exact(mt), both(member(form, d, ds, Exact{}), declares(c, legacy, s)))",
    ),
    "refusal_requires_the_dataset_too": (
        _LAW_BLIND,
        _REFUSES,
        "  both(exact(ds), both(member(form, d, Exact{}, mt), declares(c, legacy, s)))",
    ),
    "refusal_ignores_scoring": (
        "scoring_declaration_decides",
        "    case SRetired{}:\n      True{}",
        "    case SRetired{}:\n      False{}",
    ),
    "scoring_switched_off_counts": (
        "scoring_declaration_decides",
        "    case SOff{}:\n      False{}",
        "    case SOff{}:\n      True{}",
    ),
    "refusal_ignores_metrics_compute": (
        "compute_declaration_decides",
        "    case CRetired{}:\n      True{}",
        "    case CRetired{}:\n      False{}",
    ),
    "legacy_flag_counts_with_a_compute_list": (
        "scoring_declaration_decides",
        "    case CClean{}:\n      False{}",
        "    case CClean{}:\n      legacy",
    ),
    "legacy_flag_ignored": (
        "compute_declaration_decides",
        "    case CNone{}:\n      legacy",
        "    case CNone{}:\n      False{}",
    ),
    # the load-time consistency rule
    "load_ignores_the_model_type": (
        _LAW_LOAD,
        "    case Declared{}:\n      foreign_model(mt)\n",
        "    case Declared{}:\n      False{}\n",
    ),
    "load_refuses_the_cohorts_own_model": (
        _LAW_LOAD,
        "    case Declared{}:\n      foreign_model(mt)\n",
        "    case Declared{}:\n      exact(mt)\n",
    ),
    "load_takes_a_near_miss_model_type_for_the_cohorts": (
        _LAW_LOAD,
        "    case Near{}:\n      True{}\n",
        "    case Near{}:\n      False{}\n",
    ),
    "load_admits_an_unknown_cohort_value": (
        "a_wrong_value_is_refused_at_load",
        _WRONG_LOAD,
        "    case Wrong{}:\n      False{}\n    case NoKey{}:\n      False{}\n",
    ),
    "converse_rule_refuses_an_undeclared_key_on_a_foreign_model": (
        _LAW_NONE,
        _WRONG_LOAD,
        "    case Wrong{}:\n      True{}\n    case NoKey{}:\n      foreign_model(mt)\n",
    ),
    "converse_rule_refuses_a_missing_block_on_a_foreign_model": (
        _LAW_NONE,
        _UNDECLARED_LOAD,
        _UNDECLARED_LOAD.replace(_BLOCK_FALSE, "    case NoBlock{}:\n      foreign_model(mt)\n"),
    ),
}
