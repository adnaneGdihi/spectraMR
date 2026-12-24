"""Fixtures for the Bend formal layer: locate the toolchain, run a file, find law sets."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import bend_toolchain
import pytest


@pytest.fixture(scope="session")
def bend_bin() -> str:
    path = bend_toolchain.find_bend()
    if path is None:
        pytest.skip("bend is not installed (curl -fsSL https://bend-lang.com/install.sh | sh)")
    return path


@pytest.fixture(scope="session")
def run_bend(bend_bin: str) -> Callable[..., subprocess.CompletedProcess[str]]:
    env = bend_toolchain.bend_env(bend_bin)

    def _run(file: Path, *args: str, timeout: int = 600) -> subprocess.CompletedProcess[str]:
        return bend_toolchain.run_bend(bend_bin, file, *args, timeout=timeout, env=env)

    return _run


@pytest.fixture(scope="session")
def bend_cases(run_bend, tmp_path_factory) -> Callable[..., Any]:
    """``bend_cases(name, programs, model=...)``: ``run_cases`` in a fresh directory ``name``."""

    def _cases(name: str, programs: str | Iterable[str], **kw: Any) -> Any:
        return bend_toolchain.run_cases(run_bend, tmp_path_factory.mktemp(name), programs, **kw)

    return _cases
