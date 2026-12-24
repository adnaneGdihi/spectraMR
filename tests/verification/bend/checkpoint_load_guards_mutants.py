"""Planted model mutations for execute/checkpoint_load_guards: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "execute/checkpoint_load_guards"

_LOAD = "Load{}"


def _nm(g: str, k: str) -> str:
    return f"          Refuse{{{k}{{}}}}"


def _honour(ind: str, eq: str, ne: str, other: str) -> str:
    """A ``match d`` over the four declaration states: ``eq``/``ne`` for a declared fact, else ``other``."""
    pad = " " * len(ind)
    return (
        f"{pad}match d:\n{pad}  case NoDecl{{}}:\n{pad}    {other}\n{pad}  case OtherDecl{{}}:\n"
        f"{pad}    {other}\n{pad}  case DeclEq{{}}:\n{pad}    {eq}\n{pad}  case DeclNe{{}}:\n{pad}    {ne}"
    )


def _family(
    g: str, counted: bool, mismatch: str, unm: str, many: str
) -> dict[str, tuple[str, str, str]]:
    """The mutations of one marker guard: its unmarked rows, its stamped rows, its several-markers row."""
    eq, ne = ("OneEq", "OneNe") if counted else ("AtBuild", "OffBuild")
    refuse_unm, refuse_mis = f"Refuse{{{unm}{{}}}}", f"Refuse{{{mismatch}{{}}}}"
    row = lambda case, what: f"        case {case}{{}}:\n          {what}"  # noqa: E731
    law = lambda tail: f"{g}_{tail}"  # noqa: E731
    stamped = f"    case {ne}{{}}:\n      {refuse_mis}\n"
    stamped_eq = f"    case {eq}{{}}:\n      Load{{}}\n"
    muts = {
        f"{g}_an_unmarked_state_loads_without_a_declaration": (
            law("an_unmarked_state_without_a_declaration_refuses"),
            row("NoDecl", refuse_unm),
            row("NoDecl", _LOAD),
        ),
        f"{g}_a_declaration_for_another_fact_is_accepted": (
            law("a_declaration_for_another_fact_does_not_count"),
            row("OtherDecl", refuse_unm),
            row("OtherDecl", _LOAD),
        ),
        f"{g}_a_declaration_unlike_the_build_loads": (
            law("a_declaration_unlike_the_build_refuses_an_unmarked_state"),
            row("DeclNe", refuse_mis),
            row("DeclNe", _LOAD),
        ),
        f"{g}_a_declaration_equal_to_the_build_is_ignored": (
            law("a_declaration_equal_to_the_build_loads_an_unmarked_state"),
            row("DeclEq", _LOAD) + "\n" + row("DeclNe", refuse_mis),
            row("DeclEq", refuse_unm) + "\n" + row("DeclNe", refuse_mis),
        ),
        f"{g}_comparison_inverted": (
            law("a_marker_equal_to_the_build_loads"),
            stamped_eq + stamped,
            f"    case {eq}{{}}:\n      {refuse_mis}\n    case {ne}{{}}:\n      Load{{}}\n",
        ),
        f"{g}_a_declaration_overrides_a_marker_unlike_the_build": (
            law("a_marker_unlike_the_build_refuses"),
            stamped,
            f"    case {ne}{{}}:\n" + _honour("      ", _LOAD, refuse_mis, refuse_mis) + "\n",
        ),
        f"{g}_a_declaration_overrides_a_marker_equal_to_the_build": (
            law("a_marker_equal_to_the_build_loads"),
            stamped_eq + stamped,
            f"    case {eq}{{}}:\n" + _honour("      ", _LOAD, refuse_mis, _LOAD) + "\n" + stamped,
        ),
    }
    if counted:
        old = f"    case Many{{}}:\n      Refuse{{{many}{{}}}}"
        muts[f"{g}_several_markers_first_wins"] = (
            law("several_markers_refuse"),
            old,
            "    case Many{}:\n      Load{}",
        )
        muts[f"{g}_a_declaration_rescues_several_markers"] = (
            law("several_markers_refuse"),
            old,
            "    case Many{}:\n"
            + _honour("      ", _LOAD, f"Refuse{{{many}{{}}}}", f"Refuse{{{many}{{}}}}"),
        )
    return muts


#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route.
MODEL: dict[str, tuple[str, str, str]] = {
    **_family("arch", False, "KArch", "KUnmarkedArch", ""),
    **_family("units", True, "KUnits", "KUnmarkedUnits", "KUnits"),
    **_family("scale", True, "KScale", "KUnmarkedScale", "KScaleMany"),
    **_family("rule", False, "KRule", "KUnmarkedRule", ""),
    "residual_both_markers_are_not_refused": (
        "residual_both_markers_refuse",
        "        case True{}:\n          Refuse{KBoth{}}\n        case False{}:\n          residual_vs(True{}, built_input)",
        "        case True{}:\n          residual_vs(True{}, built_input)\n        case False{}:\n          residual_vs(True{}, built_input)",
    ),
    "residual_an_unmarked_state_loads_without_a_declaration": (
        "residual_an_unmarked_state_without_a_declaration_refuses",
        "        case NoDecl{}:\n          Refuse{KUnmarkedResidual{}}",
        "        case NoDecl{}:\n          Load{}",
    ),
    "residual_a_declaration_for_another_fact_is_accepted": (
        "residual_a_declaration_for_another_fact_does_not_count",
        "        case OtherDecl{}:\n          Refuse{KUnmarkedResidual{}}",
        "        case OtherDecl{}:\n          Load{}",
    ),
    "residual_a_declaration_unlike_the_build_loads": (
        "residual_a_declaration_unlike_the_build_refuses_an_unmarked_state",
        "        case DeclNe{}:\n          Refuse{KResidual{}}",
        "        case DeclNe{}:\n          Load{}",
    ),
    "residual_a_declaration_equal_to_the_build_is_ignored": (
        "residual_a_declaration_equal_to_the_build_loads_an_unmarked_state",
        "        case DeclEq{}:\n          Load{}\n        case DeclNe{}:\n          Refuse{KResidual{}}",
        "        case DeclEq{}:\n          Refuse{KUnmarkedResidual{}}\n        case DeclNe{}:\n          Refuse{KResidual{}}",
    ),
    "residual_owner_without_a_marker_loads": (
        "residual_owner_without_a_marker_refuses",
        "    case True{}:\n      Refuse{KPredates{}}",
        "    case True{}:\n      Load{}",
    ),
    "residual_owner_honours_a_declaration": (
        "residual_owner_without_a_marker_refuses",
        "    case True{}:\n      Refuse{KPredates{}}",
        "    case True{}:\n"
        + _honour("      ", _LOAD, "Refuse{KPredates{}}", "Refuse{KPredates{}}"),
    ),
    "residual_input_marker_comparison_inverted": (
        "residual_input_marker_matches_an_input_build",
        "        case False{}:\n          residual_vs(True{}, built_input)",
        "        case False{}:\n          residual_vs(False{}, built_input)",
    ),
    "residual_none_marker_comparison_inverted": (
        "residual_none_marker_matches_a_none_build",
        "    case True{}:\n      residual_vs(False{}, built_input)\n    case False{}:\n      residual_unmarked",
        "    case True{}:\n      residual_vs(True{}, built_input)\n    case False{}:\n      residual_unmarked",
    ),
    "residual_a_declaration_overrides_the_input_marker": (
        "residual_input_marker_matches_an_input_build",
        "        case False{}:\n          residual_vs(True{}, built_input)",
        "        case False{}:\n"
        + _honour("          ", _LOAD, "Refuse{KResidual{}}", "residual_vs(True{}, built_input)"),
    ),
    "residual_a_declaration_overrides_the_none_marker": (
        "residual_none_marker_matches_a_none_build",
        "    case True{}:\n      residual_vs(False{}, built_input)\n    case False{}:\n      residual_unmarked",
        "    case True{}:\n"
        + _honour("      ", _LOAD, "Refuse{KResidual{}}", "residual_vs(False{}, built_input)")
        + "\n    case False{}:\n      residual_unmarked",
    ),
    "horizon_stamp_comparison_inverted": (
        "horizon_a_stamp_equal_to_the_build_loads",
        "    case AtBuild{}:\n      named(AtBuild{}, allow, resume)",
        "    case AtBuild{}:\n      named(OffBuild{}, allow, resume)",
    ),
    "horizon_other_ladder_loads": (
        "horizon_a_stamp_from_another_ladder_refuses",
        "    case OffBuild{}:\n      named(OffBuild{}, allow, resume)",
        "    case OffBuild{}:\n      named(AtBuild{}, allow, resume)",
    ),
    "horizon_cross_ladder_on_a_resume": (
        "horizon_a_resume_never_crosses_ladders",
        "        case True{}:\n          Refuse{k}\n        case False{}:\n          Load{}",
        "        case True{}:\n          Load{}\n        case False{}:\n          Load{}",
    ),
    "horizon_no_evidence_matches_anything": (
        "horizon_no_evidence_refuses",
        "    case NoMark{}:\n      transfer(allow, resume, KNoEvidence{})",
        "    case NoMark{}:\n      Load{}",
    ),
    "horizon_declaration_ignored": (
        "horizon_a_declaration_names_the_ladder",
        "    case NoMark{}:\n      l\n",
        "    case NoMark{}:\n      NoMark{}\n",
    ),
    "horizon_record_ignored": (
        "horizon_the_run_record_names_the_ladder",
        "    case AtBuild{}:\n      AtBuild{}\n    case OffBuild{}:\n      OffBuild{}",
        "    case AtBuild{}:\n      l\n    case OffBuild{}:\n      l",
    ),
    "horizon_contradiction_not_checked": (
        "horizon_a_contradicted_declaration_refuses",
        "        case True{}:\n          flip(lr)",
        "        case True{}:\n          False{}",
    ),
    "horizon_agreement_read_as_contradiction": (
        "horizon_a_contradicted_declaration_refuses",
        "        case True{}:\n          flip(lr)",
        "        case True{}:\n          lr",
    ),
}
