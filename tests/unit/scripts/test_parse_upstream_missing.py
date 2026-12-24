"""A dispatcher upstream skip is its own family, never a pass (planted violation)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "parse_dispatch_logs",
    Path(__file__).resolve().parents[3] / "scripts" / "parse_dispatch_logs.py",
)
assert _SPEC and _SPEC.loader
_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_mod)
_classify = _mod._classify


def test_an_upstream_skip_is_not_a_pass_even_with_a_clean_exit() -> None:
    err = "[SKIP-UPSTREAM] arm.yaml: vae = res/s1__smoke/x.safetensors was not produced\n"
    out = "End: smoke (task 0 exit 0)\n"
    family, detail = _classify(out, err)
    assert family == "upstream_missing"
    assert "SKIP-UPSTREAM" in detail


def test_a_clean_run_without_the_skip_marker_still_passes() -> None:
    family, _ = _classify("End: smoke (task 0 exit 0)\n", "")
    assert family == "exit_ok"
