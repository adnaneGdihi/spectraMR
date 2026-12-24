"""Prototype of the F10 study-baseline refusal (SPEC-LIFECYCLE-001 F10). Not registered, not imported.

``norm_stats_adapt`` itself is the ``spectra_tta`` weight objective of that name (``tto/``); only the
campaign-level refusal below is still a prototype.
"""

from collections.abc import Mapping, Sequence
from typing import Any


class MissingNormStatBaselineError(ValueError):
    """An adaptation study over a model with running-stat norms has no ``norm_stats_adapt`` arm."""


def require_norm_stat_baseline(
    experiments: Sequence[Mapping[str, Any]], *, model_has_running_stats: bool
) -> None:
    """Refuse an ``adapt`` study over a running-stat model that lacks a ``norm_stats_adapt`` arm.

    The arm is a ``spectra_tta`` experiment whose ``objective`` is ``norm_stats_adapt``. A model with
    no running-stat norm needs no baseline (the objective refuses it at construction).
    Campaign-level only (the T2 ``MODULE_TREE`` witness is the implementation's owner).
    SPEC-LIFECYCLE-001 F10. Host-side once per campaign; prototype, not measured.
    """
    raise NotImplementedError("SPEC-LIFECYCLE-001 F10")
