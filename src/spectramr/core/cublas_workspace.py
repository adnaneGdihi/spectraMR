"""The cuBLAS workspace value that makes reductions reproducible, and its one setter.

Call ``ensure_cublas_workspace`` before ``import torch``: cuBLAS reads the variable when its handle is created.
"""

import os

from spectramr.core.env_names import CUBLAS_WORKSPACE_CONFIG

CUBLAS_WORKSPACE_DETERMINISTIC = ":4096:8"


def ensure_cublas_workspace() -> None:
    """Default ``CUBLAS_WORKSPACE_CONFIG`` to the deterministic value; a value the user set stays."""
    os.environ.setdefault(CUBLAS_WORKSPACE_CONFIG, CUBLAS_WORKSPACE_DETERMINISTIC)
