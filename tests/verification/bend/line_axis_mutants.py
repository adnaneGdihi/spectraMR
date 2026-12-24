"""Planted model mutations for physics/line_axis: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "physics/line_axis"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "default_axis": (
        "no_default_axis",
        "    case Undeclared{}:\n      Refused{}",
        "    case Undeclared{}:\n      Y{}",
    ),
    "readout_same_as_phase": (
        "readout_is_the_other_axis",
        "    case Readout{}:\n      other(pe_axis(p))",
        "    case Readout{}:\n      pe_axis(p)",
    ),
    "bad_axis_guessed": (
        "bad_axis_refuses",
        "    case BadPe{}:\n      Refused{}",
        "    case BadPe{}:\n      Y{}",
    ),
    "unknown_direction_default": (
        "unknown_direction_refuses",
        "    case BadDir{}:\n      Refused{}",
        "    case BadDir{}:\n      Y{}",
    ),
    "pe_axis_swapped": (
        "phase_removes_pe_lines_y",
        "    case PeY{}:\n      Y{}",
        "    case PeY{}:\n      X{}",
    ),
    "raw_axis_follows_pe": (
        "raw_y_is_literal",
        "    case RawY{}:\n      Y{}",
        "    case RawY{}:\n      pe_axis(p)",
    ),
    "absent_direction_default": (
        "absent_direction_refuses",
        "    case Absent{}:\n      Refused{}",
        "    case Absent{}:\n      Y{}",
    ),
    "absent_direction_follows_pe": (
        "absent_direction_refuses",
        "    case Absent{}:\n      Refused{}",
        "    case Absent{}:\n      pe_axis(p)",
    ),
    "raw_x_follows_pe": (
        "model_is_spec",
        "    case RawX{}:\n      X{}",
        "    case RawX{}:\n      other(pe_axis(p))",
    ),
}
