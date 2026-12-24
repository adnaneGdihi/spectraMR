"""Planted model mutations for runtime/device_contract: (law, old, new) edits of its model.bend."""

from __future__ import annotations

LAW_SET = "runtime/device_contract"

#: name -> (the law that alone rejects it, old, new): one edit of model.bend per route,
#: each of which must turn PROOF.bend red (constitution Article 16).
MODEL: dict[str, tuple[str, str, str]] = {
    "silent_cpu_fallback": (
        "no_silent_cpu_on_heavy",
        "when(heavy, when(force, OnCpu{True{}}, Refused{}), OnCpu{force})",
        "OnCpu{force}",
    ),
    "cuda_relaxed_to_cpu": (
        "explicit_cuda_never_cpu",
        "    case Cuda{}:\n      when(cuda, OnCuda{}, Refused{})",
        "    case Cuda{}:\n      when(cuda, OnCuda{}, OnCpu{False{}})",
    ),
    "mps_relaxed_to_cpu": (
        "explicit_mps_never_cpu",
        "    case Mps{}:\n      when(mps, OnMps{}, Refused{})",
        "    case Mps{}:\n      when(mps, OnMps{}, OnCpu{False{}})",
    ),
    "bad_index_is_device_0": (
        "bad_cuda_index_refuses",
        "    case CudaBadIndex{}:\n      Refused{}",
        "    case CudaBadIndex{}:\n      when(cuda, OnCuda{}, Refused{})",
    ),
    "unknown_spec_is_auto": (
        "unknown_spec_refuses",
        "    case BadSpec{}:\n      Refused{}",
        "    case BadSpec{}:\n      auto(heavy, cuda, mps, force)",
    ),
    "bad_env_ignored": (
        "bad_env_refuses",
        "when(env_ok(e), by_spec(s, heavy, cuda, mps, forced(e)), Refused{})",
        "by_spec(s, heavy, cuda, mps, forced(e))",
    ),
    "force_cpu_forces": (
        "force_cpu_permits_not_forces",
        "  when(cuda, OnCuda{}, when(mps, OnMps{},"
        " when(heavy, when(force, OnCpu{True{}}, Refused{}), OnCpu{force})))",
        "  when(force, OnCpu{True{}}, when(cuda, OnCuda{}, when(mps, OnMps{},"
        " when(heavy, Refused{}, OnCpu{False{}}))))",
    ),
    "force_cpu_never_permits": (
        "force_cpu_permits_cpu",
        "when(heavy, when(force, OnCpu{True{}}, Refused{}), OnCpu{force})",
        "when(heavy, Refused{}, OnCpu{force})",
    ),
    "auto_skips_cuda": (
        "auto_runs_on_cuda_when_present",
        "when(cuda, OnCuda{}, when(mps, OnMps{}, when(heavy",
        "when(False{}, OnCuda{}, when(mps, OnMps{}, when(heavy",
    ),
    "auto_skips_mps": (
        "auto_runs_on_mps_without_cuda",
        "when(mps, OnMps{}, when(heavy",
        "when(False{}, OnMps{}, when(heavy",
    ),
    "cuda_refused_when_present": (
        "explicit_cuda_runs_when_present",
        "    case Cuda{}:\n      when(cuda, OnCuda{}, Refused{})",
        "    case Cuda{}:\n      Refused{}",
    ),
    "mps_refused_when_present": (
        "explicit_mps_runs_when_present",
        "    case Mps{}:\n      when(mps, OnMps{}, Refused{})",
        "    case Mps{}:\n      Refused{}",
    ),
    "light_cpu_claims_opt_in": (
        "model_is_spec",
        "Refused{}), OnCpu{force})",
        "Refused{}), OnCpu{True{}})",
    ),
    "index_off_by_one": (
        "cuda_index_out_of_range_refuses",
        "  match count:\n    case 0n:\n      False{}",
        "  match count:\n    case 0n:\n      match n:\n        case 0n:\n          True{}\n"
        "        case 1n+m:\n          False{}",
    ),
    "index_never_checked": (
        "cuda_index_out_of_range_refuses",
        "        case At{+n}:\n          has_index(count, n)",
        "        case At{+n}:\n          True{}",
    ),
    "in_range_index_refused": (
        "cuda_index_in_range_runs",
        "        case 0n:\n          True{}\n        case 1n+m:\n          has_index(c, m)",
        "        case 0n:\n          False{}\n        case 1n+m:\n          has_index(c, m)",
    ),
}
