"""Shared plumbing for the characterisation goldens under ``tests/fixtures/golden/``.

A golden pins what ``dev`` does today so a file split can be shown not to change it.
Expected values are regenerated only by hand, with ``SPECTRAMR_REGEN_GOLDEN=1``, and only
alongside an intended behaviour change that the commit names.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

GOLDEN_ROOT = Path(__file__).resolve().parent / "golden"
REGEN_ENV = "SPECTRAMR_REGEN_GOLDEN"
REGEN_HINT = (
    f"If and only if this behaviour change is intended, regenerate with "
    f"`{REGEN_ENV}=1 pytest <this file>` and name the change in the commit."
)
# A path no machine has: every relative data path resolves under it, so the dumps
# and the existence checks read the same on a laptop and on the cluster lane.
FAKE_ROOT = "/spectramr-golden-root"


def regenerating() -> bool:
    return os.environ.get(REGEN_ENV) == "1"


def pin_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Remove the host-specific inputs the units under test read."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SPECTRAMR_ROOT", FAKE_ROOT)
    monkeypatch.setenv("USER", "golden")
    for name in ("SPECTRAMR_LEGACY_CLUSTER_PREFIX", "SPECTRAMR_ALLOW_MAMBA_FALLBACK"):
        monkeypatch.delenv(name, raising=False)


def load_json(path: Path) -> Any:
    if not path.is_file():
        pytest.fail(f"golden fixture {path} is missing. {REGEN_HINT}")
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any, *, indent: int | None = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=indent, sort_keys=True) + "\n")


def golden_json(path: Path, compute: Callable[[], Any], *, indent: int | None = 1) -> Any:
    """Return the committed golden; under the regen flag, rewrite it and skip."""
    if regenerating():
        write_json(path, compute(), indent=indent)
        pytest.skip(f"regenerated {path}")
    return load_json(path)
