"""The undersampling blocks an arm resolves into a k-space mask process.

``resolve_undersampling_kwargs`` is reached from two declarations: the
``kspace_cold_diffusion`` generator resolves ``undersampling:`` with its
``model_kwargs`` as overrides, and a published baseline scored on the cohort ladder
resolves ``training.scoring_ladder.undersampling`` alone. The ``resolved_config.json``
stamp and the audit's ``density_power`` refusal both read this list, so they judge
the same blocks the runtime builds from.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

__all__ = ["KSPACE_GENERATOR_MODEL_TYPES", "MaskProcessSurface", "mask_process_surfaces"]

#: The registered names of ``KSpaceColdDiffusionGenerator``, whose constructor resolves
#: ``undersampling:``; pinned against the model registry by the paired test.
KSPACE_GENERATOR_MODEL_TYPES = frozenset(
    {"kspace_cold_diffusion", "kspace_cold_diffusion_generator"}
)

#: ``(yaml path of the block, the block, the overrides it is resolved with)``.
MaskProcessSurface = tuple[str, Any, Mapping[str, Any] | None]


def mask_process_surfaces(settings: Any) -> list[MaskProcessSurface]:
    """Every undersampling block ``settings`` resolves into a mask process, in build order."""
    surfaces: list[MaskProcessSurface] = []
    model = getattr(settings, "model", None)
    if getattr(model, "model_type", None) in KSPACE_GENERATOR_MODEL_TYPES:
        overrides = dict(getattr(model, "model_kwargs", None) or {})
        surfaces.append(("undersampling", getattr(settings, "undersampling", None), overrides))
    ladder = getattr(getattr(settings, "training", None), "scoring_ladder", None)
    if ladder is not None:
        surfaces.append(("training.scoring_ladder.undersampling", ladder.undersampling, None))
    return surfaces
