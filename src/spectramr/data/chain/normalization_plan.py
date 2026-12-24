"""How an arm normalizes, decided once: domain, place in the chain, statistics, and why.

:func:`resolve_normalization` is the one decider. It folds the legacy image flags, applies
the k-space-wins exclusion, and builds both specs through the resolvers in
:mod:`spectramr.data.plane.project.normalization`. The chain, the run provenance and the audit
read the resulting :class:`NormalizationPlan` instead of re-reading ``data.processing``.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from spectramr.data.chain.image_stage import image_stage_for
from spectramr.data.chain.stages import StagePlacement
from spectramr.data.normalization import image_spec
from spectramr.data.normalization.image_spec import ImageNormalizationSpec
from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec, enabled_kspace_spec
from spectramr.data.plane_spec.coil_plan import coil_mode_of
from spectramr.data.signal_domain import is_complex_kspace_input

logger = logging.getLogger(__name__)

#: The ``data.processing`` knobs that decide normalization, and the
#: :class:`~spectramr.data.chain.chain_config.TransformChainConfig` field carrying each.
CHAIN_FIELD_OF_KNOB: dict[str, str] = {
    "enable_kspace_normalization": "normalize_kspace",
    "kspace_percentile": "kspace_percentile",
    "enable_log_scaling": "log_scaling",
    "log_scaling_center_fraction": "log_scaling_center_fraction",
    "kspace_scale_domain": "kspace_scale_domain",
    "kspace_scale_reference": "kspace_scale_reference",
    "normalization_type": "normalization_type",
    "normalization_kwargs": "normalization_kwargs",
    "enable_image_normalization": "normalize_images",
    "enable_image_rescale": "rescale_images",
}

#: Legacy image flags and the ``normalization_type`` each stood for, in precedence order.
_LEGACY_IMAGE_FLAGS: dict[str, str] = {
    "enable_image_normalization": "standard",
    "enable_image_rescale": "minmax",
}

#: The chain slot each domain's normalizer occupies; k-space shares the mask's row and runs first.
_PLACEMENT: dict[str, StagePlacement | None] = {
    "kspace": StagePlacement.MASK,
    "image": StagePlacement.IMAGE_NORMALIZE,
    "none": None,
}

#: What the train, val and infer loaders apply: one chain decision serves all three.
_ROLES: tuple[str, ...] = ("train", "val", "infer")


def _field(node: Any, name: str, *, required: bool = False) -> Any:
    """``node.name`` on a schema or ``node[name]`` on a dumped dict; ``None`` when absent."""
    if isinstance(node, Mapping):
        return node[name] if required else node.get(name)
    if required:
        return getattr(node, name)
    return getattr(node, name, None)


def declared_knobs(processing: Any) -> frozenset[str]:
    """The normalization knobs ``data.processing`` set explicitly rather than defaulted."""
    return frozenset(getattr(processing, "model_fields_set", ())) & frozenset(CHAIN_FIELD_OF_KNOB)


def dataset_normalization_options(processing: Any) -> dict[str, Any]:
    """The k-space normalization options a dataset constructor takes, under the chain's names."""
    knobs = ("enable_kspace_normalization", "kspace_percentile", "enable_log_scaling")
    return {CHAIN_FIELD_OF_KNOB[k]: _field(processing, k, required=True) for k in knobs}


def check_kspace_percentile(percentile: float) -> None:
    """Raise unless the k-space percentile is a quantile fraction in (0, 1]."""
    if percentile <= 0 or percentile > 1:
        raise ValueError(f"kspace_percentile must be in (0, 1], got {percentile}")


def _image_type(processing: Any) -> str:
    """The declared ``normalization_type`` after the legacy-flag fold.

    Raises:
        ValueError: Both legacy flags are set and no type is declared.
    """
    declared = _field(processing, "normalization_type", required=True)
    flags = [
        kind
        for name, kind in _LEGACY_IMAGE_FLAGS.items()
        if _field(processing, name, required=True)
    ]
    if declared != "none":
        if flags:
            logger.warning(
                "[CONFIG] Legacy image normalization flags %s are ignored: "
                "data.processing.normalization_type=%r is declared.",
                [n for n in _LEGACY_IMAGE_FLAGS if _field(processing, n, required=True)],
                declared,
            )
        return declared
    if len(flags) > 1:
        raise ValueError(
            "[CRITICAL] Multiple image normalization strategies detected: "
            "data.processing.enable_image_normalization and enable_image_rescale are both "
            "true. Declare one data.processing.normalization_type instead."
        )
    return flags[0] if flags else declared


def unsafe_image_normalizer(processing: Any, config: Any) -> tuple[str, ImageNormalizationSpec] | None:
    """The declared image type and its spec when it would run, not phase-safe, on served complex
    k-space; ``None`` when k-space normalization takes precedence or the spec is safe.

    ``config`` is the arm's ``TransformChainConfig``.
    """
    if config.normalize_kspace:
        return None
    image_type = _image_type(processing)
    spec = ImageNormalizationSpec.from_declared(
        normalization_type=image_type,
        dataset_type=config.dataset_type,
        normalization_kwargs=config.normalization_kwargs,
    )
    serves_kspace = is_complex_kspace_input(
        config.dataset_type, config.coil_plan.mode, declared_output=config.output_domain
    )
    return None if spec.phase_safe or not serves_kspace else (image_type, spec)


@dataclass(frozen=True)
class NormalizationPlan:
    """The resolved normalization of one arm.

    Attributes:
        kspace: The k-space spec; the same one the inference strategies resolve.
        image: The image spec, or ``None`` when k-space normalization takes precedence.
        image_type: ``normalization_type`` after the legacy-flag fold.
        declared: The knobs of :data:`CHAIN_FIELD_OF_KNOB` the config set explicitly, or
            ``None`` when resolved from a dumped dict, which cannot tell declared from defaulted.
    """

    kspace: KSpaceNormalizationSpec
    image: ImageNormalizationSpec | None
    image_type: str
    declared: frozenset[str] | None = frozenset()

    @property
    def domain(self) -> str:
        """``kspace``, ``image`` or ``none``: where the data is normalized."""
        if self.kspace.enabled:
            return "kspace"
        if self.image is not None and self.image.enabled:
            return "image"
        return "none"

    @property
    def placement(self) -> StagePlacement | None:
        """The chain slot of the normalizer; k-space sits before the mask in that slot."""
        return _PLACEMENT[self.domain]

    @classmethod
    def from_config(cls, config: Any) -> NormalizationPlan:
        """Resolve from ``TrainingSettings``, a data config, or either as a ``model_dump()`` dict.

        Raises:
            ValueError: An unknown type, a contradictory declaration, or an image
                normalizer that would run on complex k-space.
            KeyError: A dict config without a ``data.processing`` block or one of its knobs.
        """
        data = _field(config, "data") or config
        processing = _field(data, "processing", required=True)
        return resolve_normalization(
            processing,
            dataset_type=_field(data, "dataset_type", required=True),
            coil_processing_mode=(
                coil_mode_of(data) if _field(data, "coils", required=True) is not None else None
            ),
            phase_encode_axis=_field(_field(data, "acquisition"), "phase_encode_axis"),
            # A dumped dict carries every default, so which knobs were declared is unknown.
            declared=None if isinstance(processing, Mapping) else declared_knobs(processing),
            declared_output=_field(_field(data, "domain"), "output"),
        )

    def provenance(self) -> dict[str, Any]:
        """Declared versus applied, for the run record.

        Raises:
            ValueError: The plan was resolved from a dumped dict, so ``declared`` is unknown.
        """
        if self.declared is None:
            raise ValueError(
                "This NormalizationPlan was resolved from a model_dump() dict, which cannot tell "
                "declared knobs from defaulted ones; resolve it from the settings object to stamp "
                "provenance."
            )
        image = None
        if self.image is not None and self.image.enabled:
            cfg = self.image.config
            image = {
                "stage": image_stage_for(cfg.strategy).name,
                "strategy": cfg.strategy.value,
                "percentile": cfg.percentile,
                "out_range": list(cfg.out_range),
                "clamp": cfg.clamp,
                "min_scale": cfg.min_scale,
                "source": self.image.source,
                "statistics": "per image key",
            }
        kspace = None
        if self.kspace.enabled:
            kspace = dataclasses.asdict(self.kspace)
            kspace["statistics"] = (
                f"{self.kspace.scale_domain} p{self.kspace.percentile} of "
                f"{self.kspace.scale_reference}, per subject, on full k-space"
            )
        placement = self.placement
        return {
            "domain": self.domain,
            "placement": None if placement is None else placement.value,
            "before_mask": self.domain == "kspace",
            "kspace": kspace,
            "image": image,
            "image_type_declared": self.image_type,
            "image_skipped_for_kspace": self.image is None,
            "roles": dict.fromkeys(_ROLES, self.domain),
            "declared": sorted(self.declared),
            "defaulted": sorted(set(CHAIN_FIELD_OF_KNOB) - self.declared),
        }


def resolve_normalization(
    processing: Any,
    *,
    dataset_type: str | None,
    coil_processing_mode: str | None,
    phase_encode_axis: int | None,
    declared: frozenset[str] | None = frozenset(),
    declared_output: str | None = None,
) -> NormalizationPlan:
    """Decide how an arm normalizes from its ``data.processing`` knobs.

    Args:
        processing: The ``data.processing`` block, or a mapping with every knob of
            :data:`CHAIN_FIELD_OF_KNOB`.
        dataset_type: ``data.dataset_type``.
        coil_processing_mode: ``data.coils.processing_mode``.
        phase_encode_axis: ``data.acquisition.phase_encode_axis``.
        declared: The knobs the config set explicitly, for provenance; ``None`` when unknown.
        declared_output: ``data.domain.output``; a k-space value makes the input complex k-space.

    Raises:
        ValueError: See :meth:`NormalizationPlan.from_config`.
    """
    check_kspace_percentile(_field(processing, "kspace_percentile", required=True))
    image_type = _image_type(processing)
    kspace = KSpaceNormalizationSpec.from_data_config(
        {
            "processing": {
                name: _field(processing, name, required=True) for name in CHAIN_FIELD_OF_KNOB
            },
            "acquisition": {"phase_encode_axis": phase_encode_axis},
        }
    )
    image = image_spec.resolve_image_normalization(
        normalization_type=image_type,
        dataset_type=dataset_type,
        normalization_kwargs=_field(processing, "normalization_kwargs", required=True),
        kspace_normalization_enabled=kspace.enabled,
        coil_processing_mode=coil_processing_mode,
        declared_output=declared_output,
    )
    return NormalizationPlan(kspace=kspace, image=image, image_type=image_type, declared=declared)


__all__ = [
    "CHAIN_FIELD_OF_KNOB",
    "NormalizationPlan",
    "check_kspace_percentile",
    "dataset_normalization_options",
    "declared_knobs",
    "enabled_kspace_spec",
    "resolve_normalization",
    "unsafe_image_normalizer",
]
