"""Planted model mutations for dispatch/mask_family_resolution: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "dispatch/mask_family_resolution"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "alias_shadows_a_key": (
        "registered_name_builds_its_class",
        "      Some{c}\n    case None{}:\n      hop_class(al, rt)",
        "      hop_class(al, rt)\n    case None{}:\n      hop_class(al, rt)",
    ),
    "alias_target_dropped": (
        "alias_builds_its_targets_class",
        "    case Some{+t}:\n      rt",
        "    case Some{+t}:\n      None{}",
    ),
    "unknown_builds_a_default_family": (
        "unknown_name_builds_nothing",
        "-> +Maybe<U32>:\n  match al:\n    case None{}:\n      None{}\n    case Some{+t}:\n      rt",
        "-> +Maybe<U32>:\n  match al:\n    case None{}:\n      Some{0}\n    case Some{+t}:\n      rt",
    ),
    "native_mask_skipped": (
        "mask_name_renders_itself",
        "    case True{}:\n      Some{n}",
        "    case True{}:\n      via_canonical(rn, al, an, at)",
    ),
    "key_rendered_through_the_alias_table": (
        "registered_name_renders_its_twin",
        "    case Some{+c}:\n      an",
        "    case Some{+c}:\n      hop_twin(al, at)",
    ),
    "alias_twin_dropped": (
        "alias_renders_its_targets_twin",
        "    case Some{+t}:\n      at",
        "    case Some{+t}:\n      None{}",
    ),
    "unknown_rendered_as_a_default_mask": (
        "unknown_name_renders_nothing",
        "-> +Maybe<U32>:\n  match al:\n    case None{}:\n      None{}\n    case Some{+t}:\n      at",
        "-> +Maybe<U32>:\n  match al:\n    case None{}:\n      Some{0}\n    case Some{+t}:\n      at",
    ),
    "key_judged_by_the_alias_target": (
        "canonical_twin_is_its_own_render",
        "      own(nn, n, an)",
        "      target_twin(al, nt, at)",
    ),
    "alias_judged_by_its_own_entry": (
        "alias_twin_is_its_targets_render",
        "      target_twin(al, nt, at)",
        "      target_twin(al, nt, an)",
    ),
    "refusal_rendered": (
        "refused_on_both_paths",
        "    case None{}:\n      Refused{}",
        "    case None{}:\n      StaticOnly{0}",
    ),
    "accelerator_only_refused": (
        "accelerator_only",
        "      AccelOnly{c}",
        "      Refused{}",
    ),
    "static_only_refused": (
        "static_only",
        "      StaticOnly{m}",
        "      Refused{}",
    ),
    "split_read_as_one_family": (
        "two_families_are_split",
        "      Split{c, m}",
        "      Both{c, m}",
    ),
    "one_family_read_as_split": (
        "one_name_one_family",
        "      Both{c, m}",
        "      Split{c, m}",
    ),
}
