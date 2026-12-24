"""Planted model mutations for dispatch/process_group_backend: (law, old, new) edits of model.bend."""

from __future__ import annotations

LAW_SET = "dispatch/process_group_backend"

_CHECKED = "when(Bool.or(portable(b), bk_eq(b, n)), Use{b, src}, Refused{})"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "device_check_dropped": (
        "device_tied_backend_needs_matching_device",
        _CHECKED,
        "Use{b, src}",
    ),
    "config_backend_unchecked": (
        "config_tied_backend_needs_matching_device",
        "check(b, Config{}, dv)",
        "Use{b, Config{}}",
    ),
    "gloo_not_portable": (
        "gloo_runs_on_any_device",
        "    case Gloo{}:\n      True{}\n    case Mpi{}:",
        "    case Gloo{}:\n      False{}\n    case Mpi{}:",
    ),
    "mpi_not_portable": (
        "mpi_runs_on_any_device",
        "    case Mpi{}:\n      True{}\n    case Other{}:\n      False{}\n\ndef bk_eq",
        "    case Mpi{}:\n      False{}\n    case Other{}:\n      False{}\n\ndef bk_eq",
    ),
    "native_backend_refused": (
        "native_backend_runs_on_its_device",
        _CHECKED,
        "when(portable(b), Use{b, src}, Refused{})",
    ),
    "undeclared_defaults_to_nccl": (
        "undeclared_takes_the_native_backend",
        "      Use{n, Native{}}",
        "      Use{Nccl{}, Native{}}",
    ),
    "no_device_defaults_to_nccl": (
        "undeclared_without_device_refuses",
        "    case NoDevice{}:\n      Refused{}\n    case Device{+n}:\n      Use{n, Native{}}",
        "    case NoDevice{}:\n      Use{Nccl{}, Native{}}\n    case Device{+n}:\n      Use{n, Native{}}",
    ),
    "config_wins_over_cli": (
        "cli_backend_wins_over_config",
        "    case Declared{+b}:\n      check(b, Cli{}, dv)",
        "    case Declared{+b}:\n      from_config(cfg, dv)",
    ),
    "config_reported_as_cli": (
        "model_is_spec",
        "check(b, Config{}, dv)",
        "check(b, Cli{}, dv)",
    ),
}
