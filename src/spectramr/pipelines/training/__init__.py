"""The training pipeline: ``run_training_pipeline`` and ``TrainingLoop``, split by stage."""

from typing import Any

from spectramr.core.cublas_workspace import ensure_cublas_workspace

ensure_cublas_workspace()  # before any submodule imports torch

__all__ = ("TrainingLoop", "run_training_pipeline")

# The two public names; each resolves on first access (PEP 562), not at package import.
_LAZY: dict[str, tuple[str, str]] = {
    "run_training_pipeline": ("spectramr.pipelines.training.pipeline.run", "run_training_pipeline"),
    "TrainingLoop": ("spectramr.pipelines.training.loop.runner", "TrainingLoop"),
}


def __getattr__(name: str) -> Any:
    try:
        module, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    import importlib

    return getattr(importlib.import_module(module), attr)
