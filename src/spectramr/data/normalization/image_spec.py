"""The resolved image-domain normalization: what runs, and why it was chosen."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from spectramr.config.schemas.data.constants import PAIRED_NIFTI_DATASET_TYPES
from spectramr.data.normalization.strategy import (
    IMPLEMENTED_NORMALIZATION_TYPES,
    NormalizationConfig,
    NormalizationStrategy,
)
from spectramr.data.signal_domain import is_complex_kspace_input

logger = logging.getLogger(__name__)

#: What ``ContrastAwarePairedDataset`` applied internally before the image
#: normalization SSOT moved into the transform chain. Preserved verbatim because
#: 66 contrast-aware arms declare no ``normalization_type`` at all and therefore
#: relied on exactly these numbers; resolving them to "none" would have trained
#: those arms on unnormalized intensities.
_CONTRAST_AWARE_LEGACY_DEFAULT = NormalizationConfig(
    strategy=NormalizationStrategy.PERCENTILE,
    percentile=0.995,
    out_range=(0.0, 1.0),
    clamp=True,
    min_scale=0.05,  # noise floor: never amplify background
)


#: Strategy -> the ``normalization_kwargs`` keys an arm on it reads. The schema default is ``{}``,
#: so a present key is one the user set. ``num_virtual_coils`` is the chain reader's coil fallback.
OPTIONS_READ = {
    NormalizationStrategy.PERCENTILE: frozenset(
        {"percentile", "clamp", "min_scale", "out_range", "num_virtual_coils"}
    ),
    NormalizationStrategy.MINMAX: frozenset({"out_range"}),
    NormalizationStrategy.ZSCORE: frozenset(),
    NormalizationStrategy.NONE: frozenset({"num_virtual_coils"}),
}


@dataclass(frozen=True)
class ImageNormalizationSpec:
    """Resolved image-domain normalization: WHAT runs, and WHY it was chosen.

    One resolver, so image intensity is normalized in exactly one place. Before
    this existed there were two, and they ran back to back inside a single
    ``__getitem__``: ``ContrastAwarePairedDataset`` normalized ``input`` and
    ``target``, then called ``self.transform(subject)`` on its last line, and
    the chain it called appended a *second* normalizer whose only gate was
    ``normalize_kspace``. Reading either file alone looked correct — the same
    shape as the k-space double-normalization in #571.

    ``source`` is provenance, not decoration: which rule fired is the thing a
    reader needs when the numbers move, and it is stamped into the resolved
    config rather than left to be re-derived.
    """

    config: NormalizationConfig
    source: str

    @property
    def enabled(self) -> bool:
        return self.config.strategy is not NormalizationStrategy.NONE

    @property
    def phase_safe(self) -> bool:
        """Whether this spec is one scalar divide, so complex k-space survives it.

        Only ``percentile`` with ``clamp: false`` and the identity ``out_range``
        qualifies; a clamp zeroes every negative Re/Im value and a shift or a
        min-max/z-score mixes the real and imaginary parts.
        """
        cfg = self.config
        return not self.enabled or (
            cfg.strategy is NormalizationStrategy.PERCENTILE
            and not cfg.clamp
            and tuple(cfg.out_range) == (0.0, 1.0)
        )

    @classmethod
    def from_declared(
        cls,
        normalization_type: str,
        dataset_type: str | None,
        normalization_kwargs: dict | None = None,
    ) -> ImageNormalizationSpec:
        """Resolve the spec for an arm.

        Args:
            normalization_type: ``data.processing.normalization_type``.
            dataset_type: ``data.dataset_type`` — needed only to decide whether
                the contrast-aware legacy default applies.
            normalization_kwargs: ``data.processing.normalization_kwargs``.

        Returns:
            The resolved spec.

        Raises:
            ValueError: on an unrecognised ``normalization_type`` (via
                :meth:`NormalizationStrategy.from_string`) — never a silent
                degrade to "none" (#9) — or on a ``normalization_kwargs`` key
                that ``normalization_type`` does not read.
        """
        kwargs = normalization_kwargs or {}
        as_stored = normalization_type == "as_stored"
        try:
            strategy = NormalizationStrategy.from_string(
                "none" if as_stored else normalization_type
            )
        except ValueError as exc:
            # Re-raise in the CONFIG vocabulary. ``from_string`` reports the enum
            # members (``zscore``), but this classmethod is the config-facing
            # entry point and the author writes ``standard`` in YAML — quoting
            # the enum would name a value the schema Literal rejects.
            raise ValueError(
                f"[NORMALIZATION] Unknown normalization_type: "
                f"{normalization_type!r}. Valid values: "
                f"{', '.join(repr(v) for v in IMPLEMENTED_NORMALIZATION_TYPES)} "
                "('robust_percentile' is an alias of 'percentile', folded by "
                "NormalizationStrategy.from_string). Add the strategy "
                "to NormalizationStrategy and to IMPLEMENTED_NORMALIZATION_TYPES "
                "together if introducing one."
            ) from exc

        allowed = frozenset() if as_stored else OPTIONS_READ[strategy]
        extra = sorted(set(kwargs) - allowed)
        if extra:
            raise ValueError(
                f"[NORMALIZATION] normalization_kwargs {extra} is read by no "
                f"{normalization_type!r} stage; it takes {sorted(allowed)} "
                "(minmax also reads data.processing.rescale_percentiles)."
            )

        if strategy is NormalizationStrategy.NONE:
            if as_stored:
                return cls(
                    config=NormalizationConfig(strategy=NormalizationStrategy.NONE),
                    source="declared_as_stored",
                )
            if dataset_type in PAIRED_NIFTI_DATASET_TYPES:
                # Inherit what the dataset used to do, rather than resolving to
                # "no normalization" for an arm that never opted out of it.
                return cls(
                    config=_CONTRAST_AWARE_LEGACY_DEFAULT,
                    source="contrast_aware_legacy_default",
                )
            return cls(
                config=NormalizationConfig(strategy=NormalizationStrategy.NONE),
                source="disabled",
            )

        percentile = float(kwargs.get("percentile", 0.99))
        if percentile > 1.0:  # accept the 0-100 spelling
            percentile /= 100.0
        out_range = tuple(kwargs.get("out_range", (0.0, 1.0)))
        return cls(
            config=NormalizationConfig(
                strategy=strategy,
                percentile=percentile,
                out_range=(float(out_range[0]), float(out_range[1])),
                clamp=bool(kwargs.get("clamp", True)),
                min_scale=float(kwargs.get("min_scale", 0.0)),
            ),
            source="declared",
        )


def resolve_image_normalization(
    *,
    normalization_type: str,
    dataset_type: str | None,
    normalization_kwargs: dict | None,
    kspace_normalization_enabled: bool,
    coil_processing_mode: str | None,
    declared_output: str | None = None,
) -> ImageNormalizationSpec | None:
    """Decide, once, whether and how an arm normalizes image intensity.

    The one owner of a decision that ``build_transform_chain`` (train and val
    chains) and the predict-time normalization in ``pipelines/infer.py`` (since removed) each used to
    make with a copy of their own. A copy that drifts does not raise; it
    surfaces as a differently scaled tensor on one side of the train/predict
    pair (non-negotiable 17). Three parts, in order:

    1. **Mutual exclusion.** ``enable_kspace_normalization`` wins. Image
       normalizers clamp and shift values, which destroys complex k-space
       (negative values, phase), so an arm that normalizes k-space gets no
       image normalization at all. Returns ``None`` and says so at INFO in one
       wording, so a train log and a predict log read side by side.
    2. **Vocabulary.** The schema admits ``robust_percentile``; the enum says
       ``percentile``. The alias table in :meth:`NormalizationStrategy.from_string`
       is the only fold, reached through :meth:`ImageNormalizationSpec.from_declared`.
       No caller folds beforehand.
    3. **Resolution.** :meth:`ImageNormalizationSpec.from_declared` builds the
       spec and raises on an unknown type rather than degrading to ``'none'``
       (non-negotiable 3).
    4. **Served domain.** On an arm whose ``input`` is complex k-space at this
       chain position (:func:`~spectramr.data.signal_domain.is_complex_kspace_input`),
       a spec that is not :attr:`ImageNormalizationSpec.phase_safe` raises. The
       transform recognises k-space only by key name, and ``input`` there is
       the ``kspace`` image itself.

    Args:
        normalization_type: ``data.processing.normalization_type``, as declared.
        dataset_type: ``data.dataset_type``; decides whether the contrast-aware
            legacy default applies when the type is ``'none'``.
        normalization_kwargs: ``data.processing.normalization_kwargs``.
        kspace_normalization_enabled: ``data.processing.enable_kspace_normalization``.
        coil_processing_mode: ``data.coils.processing_mode``; with
            ``dataset_type`` it decides whether ``input`` is complex k-space.

    Returns:
        ``None`` when k-space normalization takes precedence; otherwise the
        resolved spec, whose ``enabled`` is False for ``'none'`` on a dataset
        type that never normalized internally.

    Raises:
        ValueError: On an unrecognised ``normalization_type``, or on a clamping,
            shifting or per-component image normalizer on a k-space-serving arm.
    """
    if kspace_normalization_enabled:
        if normalization_type != "none":
            logger.info(
                "[NORMALIZATION] Image normalization '%s' SKIPPED because "
                "normalize_kspace=True. Preserving complex k-space values.",
                normalization_type,
            )
        return None

    spec = ImageNormalizationSpec.from_declared(
        normalization_type=normalization_type,
        dataset_type=dataset_type,
        normalization_kwargs=normalization_kwargs,
    )
    serves_kspace = is_complex_kspace_input(
        dataset_type, coil_processing_mode, declared_output=declared_output
    )
    if not spec.phase_safe and serves_kspace:
        cfg = spec.config
        raise ValueError(
            f"[NORMALIZATION] data.processing.normalization_type={normalization_type!r} "
            f"(strategy={cfg.strategy.value}, clamp={cfg.clamp}, out_range={cfg.out_range}) "
            f"would run on complex k-space: dataset_type={dataset_type!r} with "
            f"coils.processing_mode={coil_processing_mode!r} serves k-space as 'input', "
            "and an image normalizer that clamps, shifts or treats Re/Im separately "
            "destroys it. Set data.processing.enable_kspace_normalization: true, or "
            "normalization_type 'percentile' with normalization_kwargs {clamp: false} "
            "(a pure divide), or normalization_type 'none'."
        )
    if spec.enabled:
        logger.info(
            "[NORMALIZATION] Image %s (percentile=%s, clamp=%s, min_scale=%s) -- source=%s",
            spec.config.strategy.value,
            spec.config.percentile,
            spec.config.clamp,
            spec.config.min_scale,
            spec.source,
        )
    else:
        logger.info(
            "[NORMALIZATION] Image normalization disabled "
            "(normalization_type='none' on a dataset_type that never normalized internally)."
        )
    return spec
