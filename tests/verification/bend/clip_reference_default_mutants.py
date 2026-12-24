"""Planted model mutations for construct/clip_reference_default: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "construct/clip_reference_default"

_DECLARED = "    case Some{+v}:\n      checked(vd, v)"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "default_overrides_the_declared_value": (
        "declared_value_is_applied",
        _DECLARED,
        "    case Some{+v}:\n      checked(vdef, d)",
    ),
    "unknown_falls_back_to_the_default": (
        "unknown_value_is_refused",
        _DECLARED,
        "    case Some{+v}:\n      match vd:\n        case True{}:\n          Applied{v}\n"
        "        case False{}:\n          Applied{d}",
    ),
    "silence_applies_a_literal": (
        "silence_applies_the_default",
        "      checked(vdef, d)",
        "      checked(vdef, 0)",
    ),
    "invalid_default_admitted": (
        "an_invalid_default_is_refused",
        "      checked(vdef, d)",
        "      Applied{d}",
    ),
    "stamp_records_the_default": (
        "stamp_records_the_declared_value",
        "      Stamped{v}",
        "      Stamped{d}",
    ),
    "silent_stamp_records_a_literal": (
        "stamp_records_the_default_when_silent",
        "      Stamped{d}",
        "      Stamped{0}",
    ),
    "applied_value_unstamped": (
        "applied_is_stamped",
        "      recorded(decl, d)",
        "      Unstamped{}",
    ),
    "reader_default_overrides_the_passed_value": (
        "a_passed_value_reaches_the_reader",
        "    case Some{+v}:\n      v\n",
        "    case Some{+v}:\n      d\n",
    ),
    "silent_reader_takes_a_literal": (
        "silence_takes_the_readers_default",
        "    case None{}:\n      d\n",
        "    case None{}:\n      0\n",
    ),
}
