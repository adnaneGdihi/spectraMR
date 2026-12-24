"""``ensure_cublas_workspace`` is the one setter of the cuBLAS workspace default."""

import os

from spectramr.core.cublas_workspace import CUBLAS_WORKSPACE_DETERMINISTIC, ensure_cublas_workspace
from spectramr.core.env_names import CUBLAS_WORKSPACE_CONFIG


def test_unset_variable_gets_the_deterministic_value(monkeypatch):
    monkeypatch.delenv(CUBLAS_WORKSPACE_CONFIG, raising=False)
    ensure_cublas_workspace()
    assert os.environ[CUBLAS_WORKSPACE_CONFIG] == CUBLAS_WORKSPACE_DETERMINISTIC


def test_a_value_the_user_set_is_never_overridden(monkeypatch):
    monkeypatch.setenv(CUBLAS_WORKSPACE_CONFIG, ":16:8")
    ensure_cublas_workspace()
    assert os.environ[CUBLAS_WORKSPACE_CONFIG] == ":16:8"
