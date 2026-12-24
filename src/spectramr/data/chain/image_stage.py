"""The stage each image-normalization strategy resolves to, from one table.

``minmax`` is the plane's ``RescaleIntensity``, ``zscore`` its ``ZNormalization`` under the owner's
zero-std rule; ``percentile`` is the project stage that divides by a magnitude quantile. A strategy
with no row raises.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from spectramr.data.normalization.image_spec import ImageNormalizationSpec
from spectramr.data.normalization.strategy import NormalizationStrategy
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.rules import rule
from spectramr.data.stage_common.stage_keys import IMAGE_NORMALIZATION_KEYS

if TYPE_CHECKING:
    from spectramr.data.chain.chain_config import TransformChainConfig

#: ``data.processing.rescale_percentiles`` when the arm leaves it alone.
DEFAULT_RESCALE_PERCENTILES = (0.0, 100.0)


@dataclass(frozen=True)
class ImageStage:
    """One row: the class name the chain stamps and how to build it from the resolved spec."""

    name: str
    build: Callable[[ImageNormalizationSpec, TransformChainConfig], Any]


def _rescale_intensity(spec: ImageNormalizationSpec, config: TransformChainConfig) -> Any:
    return PLANE.stock.RescaleIntensity(
        out_min_max=tuple(spec.config.out_range),
        percentiles=tuple(config.rescale_percentiles),
        include=tuple(sorted(IMAGE_NORMALIZATION_KEYS)),
    )


def _refuse_rescale_percentiles(spec: ImageNormalizationSpec, config: TransformChainConfig) -> None:
    if tuple(config.rescale_percentiles) != DEFAULT_RESCALE_PERCENTILES:
        raise ValueError(
            f"data.processing.rescale_percentiles={tuple(config.rescale_percentiles)} is read "
            f"only by normalization_type 'minmax', not {spec.config.strategy.value!r}."
        )


def _project_normalizer(spec: ImageNormalizationSpec, config: TransformChainConfig) -> Any:
    _refuse_rescale_percentiles(spec, config)
    return PLANE.twin("ImageNormalizationTransform")(spec)


def _z_normalization(spec: ImageNormalizationSpec, config: TransformChainConfig) -> Any:
    _refuse_rescale_percentiles(spec, config)
    return PLANE.stock.ZNormalization(
        zero_std=rule("kspace.zero_std").value,
        eps=spec.config.eps,
        include=tuple(sorted(IMAGE_NORMALIZATION_KEYS)),
    )


IMAGE_STAGES: dict[NormalizationStrategy, ImageStage] = {
    NormalizationStrategy.MINMAX: ImageStage("RescaleIntensity", _rescale_intensity),
    NormalizationStrategy.PERCENTILE: ImageStage(
        "ImageNormalizationTransform", _project_normalizer
    ),
    NormalizationStrategy.ZSCORE: ImageStage("ZNormalization", _z_normalization),
}


def image_stage_for(strategy: NormalizationStrategy) -> ImageStage:
    """The row of ``strategy``.

    Raises:
        ValueError: The strategy has no stage (``none`` builds none; callers check ``enabled``).
    """
    try:
        return IMAGE_STAGES[strategy]
    except KeyError:
        raise ValueError(
            f"No image-normalization stage for strategy {strategy.value!r}; "
            f"rows: {sorted(s.value for s in IMAGE_STAGES)}."
        ) from None


def build_image_stage(spec: ImageNormalizationSpec, config: TransformChainConfig) -> Any:
    """The transform that applies ``spec``."""
    return image_stage_for(spec.config.strategy).build(spec, config)


__all__ = [
    "DEFAULT_RESCALE_PERCENTILES",
    "IMAGE_STAGES",
    "ImageStage",
    "build_image_stage",
    "image_stage_for",
]
