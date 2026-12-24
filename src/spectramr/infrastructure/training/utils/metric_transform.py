"""Single resolver for the transform applied before validation metrics (#931).

A name no dispatcher branch implements raises (pitfall #9; #931 found 146 arms
naming ``ifft_mag_combine``/``ifft_mag`` and silently scoring raw tensors).
**``ifft_mag_combine`` is deliberately NOT aliased to ``ifft_magnitude``**: 112 of
those arms output images, where an IFFT gives the Fourier magnitude of an image
rather than a coil combine, so each arm needs a human decision.

**``ifft_target_magnitude`` is the one asymmetric transform.** Every other name
treats prediction and target alike, which is right only when both live in one
domain. An image-domain network over a k-space loader (the ``self_supervised``
EI arms) predicts an image while its target is the fully sampled k-space; with no
transform the auto-``magnitude`` gate scored the image against ``|k|``, whose
maximum is the DC sample at the grid centre (#2325), and ``ifft_magnitude`` would
take the Fourier magnitude of the image instead. This one brings only the target
to the image domain (:func:`kspace_rss_magnitude`) and takes the prediction's
magnitude (:func:`image_magnitude`). It is declared, never inferred: whether a
target is k-space is not recoverable from the config on every route.

**``sense_magnitude`` needs the batch's coil maps.** It scores
:math:`|\\hat S^H F^H \\cdot|` with unit-normalised maps instead of the RSS image:
the target is always the SENSE combination of its multi-coil k-space, a coil
k-space prediction is combined the same way, and a single-image prediction (EI,
SSDU) is taken as it is. The combine is owned by
:func:`spectramr.core.metrics.sense_image_metrics.sense_scoring_pair`, which the
``sense_psnr``/``sense_ssim`` metrics also call; with no maps it raises rather
than falling back to RSS. ``sense_weighted_magnitude`` is the same without the division.

**One declaration, one measurement** (owner ruling 2026-11-20).
``validation.scoring.output_transform`` is the canonical declaration; when it is
undeclared, validation scores under its schema default. ``metrics.transform`` is the
training-metrics input and may only restate that value: one that names anything else
would make ``train_<m>`` and ``val_<m>`` different measurements under one name, so
:func:`resolve_metric_transform` refuses it with :class:`MetricTransformDisagreementError`
(``strict=True``, the audit). The runtime call (``strict=False``) warns instead and
keeps the pre-ruling per-path winner -- ``metrics.transform`` on the training path,
the scoring key on the validation path -- so the ``active/`` and ``training/`` arms
that still disagree keep their numbers; the audit's
``plan.metric_transform_is_the_declared_one`` refuses them. The proven decision is
``verification/bend/measure/metric_transform``.

Otherwise, highest first: ``domain: none`` (reported as ``suppressed``: it also
switches off the caller's auto-magnitude gate); a name the caller hands in
(``diffusion.py``); the scoring declaration; the schema default. A declared ``none``
is a declaration ("no transform"); an unset field (Python ``None``) is absent.
"""

from __future__ import annotations

import logging
from typing import Any, NamedTuple

import torch

from spectramr.core.metrics.sense_image_metrics import SENSE_TRANSFORMS
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.strategies.mixins.utils import (
    _get_config_value,
    _scoring_leaf,
)

logger = logging.getLogger(__name__)

#: Names ``MetricsMixin._apply_metric_transforms`` actually dispatches. Anything
#: else reaching the dispatcher is a misconfiguration and raises (pitfall #9).
IMPLEMENTED_METRIC_TRANSFORMS: frozenset[str] = frozenset(
    {
        "ifft_magnitude",
        "ifft_sense_adjoint",
        "ifft_target_magnitude",
        "magnitude",
        *SENSE_TRANSFORMS,
    }
)

#: Values that mean "no transform". ``"none"`` is a *truthy string*: before this
#: module it became the transform name, matched no dispatcher branch and fell
#: through silently. Normalising it had to land in the same change as
#: raise-on-unknown, or the 21 arms declaring it would start crashing.
_NO_TRANSFORM_SENTINELS: frozenset[str] = frozenset({"", "none", "null"})

#: The value of ``domain`` that switches metric transforms off wholesale.
_SUPPRESSION_SENTINEL = "none"
_TRAINING = "metrics.transform"
_SCORING = "validation.scoring.output_transform"


class MetricTransformResolution(NamedTuple):
    """Which transform won, where it was declared, and whether any may run."""

    name: str | None
    source: str | None
    suppressed: bool = False

    @property
    def is_implemented(self) -> bool:
        """``False`` only for a declared name the dispatcher cannot execute."""
        return self.name is None or self.name in IMPLEMENTED_METRIC_TRANSFORMS

    def describe(self) -> str:
        """One-line provenance for the run log (pitfall #15, obligation (c))."""
        if self.suppressed:
            return "suppressed by domain: none"
        if self.name is None:
            return "none declared"
        return f"{self.name} (from {self.source})"


def canonical_metric_transform(value: Any) -> str | None:
    """Normalise one declared transform name.

    Returns ``None`` for every spelling of "no transform" and the name itself,
    lower-cased and never swallowed, for anything else -- so the caller can
    decide whether to raise.
    """
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in _NO_TRANSFORM_SENTINELS:
        return None
    return text


def _is_suppressed(validation_config: Any, metrics_config: Any) -> bool:
    """``domain: none`` on either block switches metric transforms off."""
    for declared in (
        _scoring_leaf(validation_config, "domain"),
        _get_config_value(metrics_config, "domain", None),
    ):
        if declared is not None and str(declared).strip().lower() == (_SUPPRESSION_SENTINEL):
            return True
    return False


class MetricTransformDisagreementError(ConfigurationError):
    """``metrics.transform`` names another transform than the one validation scores with."""


def scoring_default() -> str | None:
    """The schema default of ``validation.scoring.output_transform``, canonicalised (a dict read)."""
    from spectramr.config.schemas.validation import ValidationScoringConfigSchema

    field = ValidationScoringConfigSchema.model_fields["output_transform"]
    return canonical_metric_transform(field.default)


def metric_transform_disagreement(training: Any, scoring: Any) -> str | None:
    """Why ``metrics.transform`` (``training``) contradicts the scored transform, or None.

    The scored transform is the declared ``scoring`` value, else the schema default.
    """
    if training is None:
        return None
    named = canonical_metric_transform(training)
    scored = scoring_default() if scoring is None else canonical_metric_transform(scoring)
    if named == scored:
        return None
    where = "is" if scoring is not None else "is undeclared, so validation scores under"
    return (
        f"metrics.transform={named!r} but validation.scoring.output_transform {where} "
        f"{scored!r}: train_<m> and val_<m> would be different measurements under one "
        "name. Remove metrics.transform (validation.scoring.output_transform is the "
        f"canonical spelling) or make it name {scored!r}."
    )


def metric_transform_inputs(first: Any, metrics: Any, fallback: Any = None) -> tuple[Any, Any]:
    """``(metrics.transform, validation.scoring.output_transform)`` as declared, raw."""
    training = _get_config_value(first, "transform", None)
    if training is None:
        training = _get_config_value(metrics, "transform", None)
    scoring = _scoring_leaf(first, "output_transform")
    if scoring is None:
        scoring = _scoring_leaf(fallback, "output_transform")
    return training, scoring


_WARNED: set[str] = set()


def resolve_metric_transform(
    validation_config: Any = None,
    metrics_config: Any = None,
    *,
    caller_override: Any = None,
    fallback_validation_config: Any = None,
    strict: bool = False,
) -> MetricTransformResolution:
    """Resolve the transform that will actually run.

    ``validation_config`` is the dispatcher's first slot: the validation block, or the
    ``metrics`` block on the training path. ``fallback_validation_config`` supplies the
    scoring key only when the first slot declares none.

    Raises:
        MetricTransformDisagreementError: under ``strict`` when ``metrics.transform``
            contradicts the scored transform. Without ``strict`` that case warns
            and returns the per-path winner the run has always used.
    """
    training, scoring = metric_transform_inputs(
        validation_config, metrics_config, fallback_validation_config
    )
    conflict = metric_transform_disagreement(training, scoring)
    if conflict is not None and strict:
        raise MetricTransformDisagreementError(conflict)

    if _is_suppressed(validation_config, metrics_config) or _is_suppressed(
        fallback_validation_config, None
    ):
        return MetricTransformResolution(name=None, source=None, suppressed=True)
    if caller_override is not None:
        return MetricTransformResolution(canonical_metric_transform(caller_override), "caller")
    if conflict is not None:
        if conflict not in _WARNED:
            _WARNED.add(conflict)
            logger.warning("[metrics] %s The audit refuses this arm.", conflict)
        # Transitional: the first slot's own metrics.transform still wins on its path.
        first = _get_config_value(validation_config, "transform", None)
        if first is not None:
            return MetricTransformResolution(canonical_metric_transform(first), _TRAINING)
    if scoring is not None:
        return MetricTransformResolution(canonical_metric_transform(scoring), _SCORING)
    return MetricTransformResolution(name=scoring_default(), source=None)


def declared_metric_transforms(
    validation_config: Any = None, metrics_config: Any = None
) -> tuple[tuple[str, str], ...]:
    """Every ``(source, canonical name)`` declared, regardless of precedence.

    The audit needs this rather than :func:`resolve_metric_transform`: a name
    that loses the precedence contest on the validation path may still be the
    one the *training* path dispatches, so an unimplementable spelling has to be
    reported wherever it is written.
    """
    sources = (
        (
            "validation.scoring.output_transform",
            _scoring_leaf(validation_config, "output_transform"),
        ),
        ("metrics.transform", _get_config_value(metrics_config, "transform", None)),
    )
    return tuple(
        (source, canonical_metric_transform(raw))
        for source, raw in sources
        if raw is not None and canonical_metric_transform(raw) is not None
    )


def image_magnitude(image: torch.Tensor) -> torch.Tensor:
    """``[B, 1, H, W]`` magnitude of an image tensor, root-sum-of-squares over channels.

    Complex channels are taken as they are; an even real channel count is read as
    real/imag-interleaved complex channels (the layout every recon network emits);
    a single real channel is already a magnitude.
    """
    if not torch.is_complex(image) and image.shape[1] > 1:
        if image.shape[1] % 2 != 0:
            raise ValueError(
                f"image_magnitude: {image.shape[1]} real channels cannot be paired "
                "into real/imag complex channels."
            )
        image = torch.complex(image[:, 0::2], image[:, 1::2])
    return image.abs().pow(2).sum(dim=1, keepdim=True).sqrt()


def kspace_rss_magnitude(kspace: torch.Tensor) -> torch.Tensor:
    """``[B, 1, H, W]`` root-sum-of-squares image of multi-coil k-space.

    Pairs real/imag-interleaved channels into complex coils, moves each coil to
    the image domain through the physics SSOT, and RSS-combines. One coil gives
    its magnitude. An odd real channel count has no coil layout and raises.
    """
    from spectramr.infrastructure.physics.fft_ops import ifft2c

    if not torch.is_complex(kspace):
        if kspace.shape[1] % 2 != 0:
            raise ValueError(
                f"kspace_rss_magnitude: {kspace.shape[1]} real channels are not a "
                "real/imag-interleaved coil stack, so they cannot be k-space."
            )
        kspace = torch.complex(kspace[:, 0::2], kspace[:, 1::2])
    return image_magnitude(ifft2c(kspace))


__all__ = [
    "IMPLEMENTED_METRIC_TRANSFORMS",
    "MetricTransformDisagreementError",
    "MetricTransformResolution",
    "canonical_metric_transform",
    "declared_metric_transforms",
    "image_magnitude",
    "kspace_rss_magnitude",
    "metric_transform_disagreement",
    "metric_transform_inputs",
    "resolve_metric_transform",
    "scoring_default",
]
