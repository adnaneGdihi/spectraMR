"""The plane's refusal of an image normaliser that would run on served complex k-space.

A normaliser that clamps, shifts or treats Re/Im separately destroys complex k-space; only
``percentile`` with ``clamp: false`` and the identity ``out_range`` (one scalar divide) survives
it. The plane raises this itself, where it resolves its chain section, so the arm is refused by
name instead of surfacing as a bare ``ValueError`` from the Python resolver. The predicate is
the owner's: a spec that is not phase-safe, on an input that is complex k-space at the chain.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.chain.chain_config_reader import chain_config_from_settings
from spectramr.data.chain.normalization_plan import unsafe_image_normalizer
from spectramr.data.plane_spec.errors import PlaneRefused


def check_image_normalizer(processing: Any, config: Any) -> None:
    """Raise :class:`PlaneRefused` unless the arm's image normaliser is safe for what it serves.

    ``processing`` is ``data.processing``; ``config`` the arm's ``TransformChainConfig``. An arm
    that normalizes k-space takes no image normalization, so it is never refused here.
    """
    unsafe = unsafe_image_normalizer(processing, config)
    if unsafe is None:
        return
    image_type, spec = unsafe
    cfg = spec.config
    raise PlaneRefused(
        "chain",
        "normalization",
        image_type,
        "a non-phase-safe image normaliser on served complex k-space "
        f"(strategy={cfg.strategy.value}, clamp={cfg.clamp}, out_range={tuple(cfg.out_range)}; "
        f"dataset_type={config.dataset_type!r}, coils.processing_mode={config.coil_plan.mode!r}): "
        "a clamp, shift or per-component normaliser destroys it. Set "
        "data.processing.enable_kspace_normalization: true, or normalization_type 'percentile' "
        "with normalization_kwargs {clamp: false} (a pure divide, phase-safe), or 'none'",
    )


def checked_chain_config(settings: Any, patch_size: Any) -> Any:
    """The arm's chain config, once its image normaliser is known safe for the served domain."""
    config = chain_config_from_settings(settings, patch_size=patch_size)
    check_image_normalizer(settings.data.processing, config)
    return config
