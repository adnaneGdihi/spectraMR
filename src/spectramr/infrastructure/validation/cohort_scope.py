"""Which audit cohort an arm belongs to: the one it declares under ``workflow.cohort``.

A finding scoped to one cohort reads its membership here, so the witness checks and
the config-health checks name the cohort once. Membership is by declaration, never by
the YAML's path, dataset or model type: an arm moved between directories stays in its
cohort, and a ``kspace_cold_diffusion`` arm that does not declare it is not in it.
The vocabulary is ``config.schemas.enums.Cohort``; ``TrainingSettings`` refuses a
declared cohort on a model the cohort does not run.
"""

from __future__ import annotations

from typing import Any

from spectramr.config.schemas.enums import Cohort

__all__ = ["KSPACE_FILLING_COHORT", "is_kspace_filling_cohort"]

#: The k-space filling cohort: every arm that declares ``workflow.cohort: kspace_filling``.
KSPACE_FILLING_COHORT = {"workflow.cohort": Cohort.KSPACE_FILLING.value}


def _read(config: Any, path: str) -> Any:
    node = config
    for key in path.split("."):
        node = node.get(key) if isinstance(node, dict) else getattr(node, key, None)
        if node is None:
            return None
    return getattr(node, "value", node)


def is_kspace_filling_cohort(config: Any) -> bool:
    """Whether ``config`` (resolved settings or the raw YAML dict) declares the k-space filling cohort."""
    return all(_read(config, path) == value for path, value in KSPACE_FILLING_COHORT.items())
