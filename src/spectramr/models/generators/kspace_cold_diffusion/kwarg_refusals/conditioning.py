"""Contrast-conditioning refusals of the k-space generator."""

import logging
from collections.abc import Mapping
from typing import Any

from spectramr.domain.exceptions import ConfigurationError
from spectramr.models.generators.backbone_capabilities import (
    backbone_reads_timestep,
    declared_capabilities,
    timestep_reading_backbones,
)
from spectramr.models.generators.kspace_cold_diffusion.constants import (
    CONTRAST_CONDITIONED_CHAIN_BACKBONES,
)

logger = logging.getLogger(__name__)


def _conditioning_defects(backbone_type: str, kw: Mapping[str, Any]) -> list[str]:
    """A cold-diffusion backbone must read the timestep, and the contrast when one is declared.

    A registry trunk passes when its declaration says it reads the timestep or the rung mask,
    which fixes the rung under the nested ladder; one that declares it ignores the contrast
    is recorded by the generator instead. Unknown names are left to the builder, which
    raises naming every reachable backbone.
    """
    caps = declared_capabilities(backbone_type)
    if caps is None:
        return []
    if not backbone_reads_timestep(backbone_type) and not caps.reads_mask:
        return [
            f"backbone_type={backbone_type!r} never reads the diffusion timestep and reads no rung "
            "mask, so a cold-diffusion model built on it cannot tell its rungs apart. Choose a "
            f"time-conditioned backbone: {timestep_reading_backbones()}."
        ]
    num_contrasts = kw.get("num_contrasts", 0) or 0
    try:
        mode = contrast_conditioning_mode(backbone_type, num_contrasts)
    except ValueError as exc:
        return [str(exc)]
    if mode == "ignored_by_backbone" and caps.refuses_ignored_contrast:
        return [
            f"model_kwargs.num_contrasts={num_contrasts} but backbone_type={backbone_type!r} "
            "ignores the contrast embedding, so contrast conditioning would be dropped in silence. "
            f"Use one of {sorted(CONTRAST_CONDITIONED_CHAIN_BACKBONES)} or a registry trunk, or set "
            "num_contrasts: 0."
        ]
    return []


def contrast_conditioning_mode(backbone_type: str, num_contrasts: Any) -> str:
    """``off``, ``embedding`` or ``ignored_by_backbone``: the generator's contrast route.

    An embedding exists only for two or more contrasts the backbone reads; one contrast
    conditions on nothing, so it raises like any other illegal count.
    """
    if isinstance(num_contrasts, bool) or not isinstance(num_contrasts, int):
        raise ValueError(f"model_kwargs.num_contrasts={num_contrasts!r} must be an int.")
    if num_contrasts == 0:
        return "off"
    if num_contrasts < 2:
        raise ValueError(
            f"model_kwargs.num_contrasts={num_contrasts}: contrast conditioning needs at least "
            "two contrasts to tell apart; set num_contrasts: 0 for a single-contrast arm."
        )
    caps = declared_capabilities(backbone_type)
    if caps is not None and not caps.reads_contrast:
        return "ignored_by_backbone"
    return "embedding"


def contrast_index_route(mode: str, has_index: bool, num_contrasts: int) -> str:
    """``embed`` or ``none``: what forward does with a ``contrast_idx`` under ``mode``.

    A built embedding with no index, or an index with no embedding, raises; a
    backbone that declares it ignores the contrast drops the index (stamped in the
    mechanism record).
    """
    if mode == "ignored_by_backbone":
        return "none"
    if mode == "embedding":
        if not has_index:
            raise ConfigurationError(
                f"This generator was built with num_contrasts={num_contrasts} but forward "
                "received no contrast_idx: it would run without its contrast embedding, "
                "unconditioned and without a trace. Pass contrast_idx (predict: --contrast-idx)."
            )
        return "embed"
    if mode != "off":
        raise ValueError(f"unknown contrast_conditioning mode {mode!r}.")
    if has_index:
        raise ConfigurationError(
            "forward received contrast_idx but this generator was built with num_contrasts=0, "
            "so it has no contrast embedding and would drop the conditioning in silence. "
            "Set data.multi_contrast.n_contrasts to the dataset's contrast count (it sizes "
            "the embedding; model_kwargs.num_contrasts must match it or be omitted), or stop "
            "passing contrast_idx for a single-contrast arm."
        )
    return "none"
