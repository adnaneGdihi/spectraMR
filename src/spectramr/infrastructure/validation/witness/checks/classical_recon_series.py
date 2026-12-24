"""What a ``classical_recon`` arm on the k-space series loader must declare.

That loader draws its own mask and serves its own coil maps and reference images, so the rules
about stores, masking transforms and metric transforms do not apply to it.
"""

from __future__ import annotations

from typing import Any

from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.validation.config_health.support import strategy_class_tolerating
from spectramr.infrastructure.validation.witness.checks.classical_recon_masks import (
    DrawnMask,
    mask_defects,
)
from spectramr.models.generators.classical_recon_arrays import DELIVERED_AXES, KSPACE_SERIES
from spectramr.models.generators.classical_recon_frames import BASIS, TemporalBasis

__all__ = ["series_defects"]


def series_defects(settings: Any, meta: dict[str, Any]) -> list[tuple[str, str]]:
    """The defects of an arm whose ``data.dataset_type`` is :data:`KSPACE_SERIES`."""
    name, block = meta["name"], settings.data.flow_synthetic
    from spectramr.infrastructure.training.strategies.phase_contrast_recon_strategy import (
        PhaseContrastReconStrategy,
    )
    from spectramr.models.generators.classical_recon import required_arrays

    out: list[tuple[str, str]] = []
    strategy, refusal = strategy_class_tolerating(settings, tolerate=(ConfigurationError,))
    if strategy is None or not issubclass(strategy, PhaseContrastReconStrategy):
        out.append(
            (
                "training.strategy_class",
                f"{name} on {KSPACE_SERIES} is run and scored by PhaseContrastReconStrategy; this "
                f"arm resolves {refusal or strategy.__name__}.",
            )
        )
    if not block.enabled:
        out.append(
            ("data.flow_synthetic.enabled", f"{KSPACE_SERIES} needs data.flow_synthetic.enabled.")
        )
    if settings.model.in_channels != 2 * block.coils:
        out.append(
            (
                "model.in_channels",
                f"data.flow_synthetic.coils: {block.coils} gives {2 * block.coils} real/imag "
                f"channels; model.in_channels is {settings.model.in_channels}.",
            )
        )
    if other := sorted(set(required_arrays(meta)) - {BASIS}):
        out.append(
            (
                "model.model_kwargs.method",
                f"{name} requires {other}; the k-space series route hands no scan arrays.",
            )
        )
    try:
        declared = (settings.model.model_kwargs or {}).get("temporal_basis")
        if (basis := TemporalBasis.declared(declared, meta)) is not None:
            basis.refuse_frames(block.frames)
    except (TypeError, ValueError) as exc:
        out.append(("model.model_kwargs.temporal_basis", str(exc)))
    if meta["input_domain"] != "kspace" or meta["output_domain"] != "image":
        out.append(
            (
                "model.model_kwargs.method",
                f"{name} maps {meta['input_domain']} to {meta['output_domain']}; the k-space "
                "series route takes k-space and scores images.",
            )
        )
    served = [axis for axis, owner in DELIVERED_AXES.items() if owner.domain == "kspace"]
    if other := sorted(set(meta["coupled"]) - set(served)):
        out.append(
            ("data.dataset_type", f"{name} solves {other} together; {KSPACE_SERIES} has {served}.")
        )
    drawn = DrawnMask(
        "data.flow_synthetic",
        block.sampling_pattern,
        float(block.acceleration),
        float(block.center_fraction),
        "sampling_pattern",
        "acceleration",
    )
    return out + mask_defects([drawn], meta, block.coils)
