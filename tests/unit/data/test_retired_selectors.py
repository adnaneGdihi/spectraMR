"""A set retired data-layer selector fails a cold data import, whatever its value."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from spectramr.core.env import SPECTRAMR_DATA_BACKEND, SPECTRAMR_KERNELS


@pytest.mark.parametrize("name", [SPECTRAMR_DATA_BACKEND, SPECTRAMR_KERNELS])
@pytest.mark.parametrize("value", ["volumes", "ghosting=matrix", "", " "])
@pytest.mark.parametrize("module", ["spectramr.data", "spectramr.data.plane_spec.errors"])
def test_any_set_value_fails_the_import_naming_the_variable(name, value, module):
    env = dict(os.environ, **{name: value})
    out = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True, env=env
    )
    assert out.returncode != 0
    assert name in out.stderr and "retired" in out.stderr and "ValueError" in out.stderr
