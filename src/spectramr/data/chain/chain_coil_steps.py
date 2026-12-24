"""Coil steps of the transform chain: head-mounted compression, subset, whitening, late combine.

Which steps mount is decided by ``TransformChainConfig.coil_plan``; this module builds them.
"""

import functools
import logging

from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.chain.registry import build_transform
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.plane_spec.coil_keys import COIL_COMBINE_KSPACE_KEYS, MEASURED_KSPACE_KEY
from spectramr.data.plane_spec.coil_plan import unknown_coil_mode_error

logger = logging.getLogger(__name__)


def _append_svd_compression(transforms: list, config: TransformChainConfig) -> None:
    """Append the chain-owned SVD coil compression at the chain start.

    Dev compressed in the loader, on the native-resolution k-space, before every chain
    spatial step. The compression runs first here for the same reason: the basis is fitted on
    the same data. The loader's covariance basis convention is kept (``basis_solver="eigh"``).
    A declared ``svd_coil_compression`` entry on top would compress twice, so that raises.
    """
    if not config.coil_plan.chain_compresses:
        return
    if any(name == "svd_coil_compression" for name, _ in config.extra_transforms):
        raise ValueError(
            "coils.processing_mode 'svd' already compresses the coils in the chain; "
            "remove the data.processing.transforms entry 'svd_coil_compression' or drop "
            "the coils.processing_mode 'svd' (it would compress twice)."
        )

    transforms.append(
        PLANE.twin("SVDCoilCompressionOnInput")(
            num_virtual_coils=config.num_virtual_coils,
            calibration_lines=config.svd_calibration_lines,
            basis_solver="eigh",
        )
    )
    if not config.preserve_complex:
        transforms.append(PLANE.twin("ComplexToRealTransform")())


def _append_coil_subset(
    transforms: list, config: TransformChainConfig, *, train: bool
) -> None:
    """Append ``coil_dropout`` (train) or ``coil_subset`` (val), before the whitening.

    The whitening reads the published ``coil_keep`` to derive the kept block's own
    whitener, so the subset precedes it; the declared route would run after both.
    """
    for name, knob in (("coil_dropout", "dropout"), ("coil_subset", "eval_keep")):
        if any(declared == name for declared, _ in config.extra_transforms):
            raise ValueError(
                f"{name} is mounted by data.coils.{knob}, at the chain head; remove the "
                f"data.processing.transforms entry {name!r}, which would run after the "
                "whitening and the k-space normalisation."
            )
    if train and config.coil_dropout_probability > 0:
        transforms.append(
            build_transform(
                "coil_dropout",
                probability=config.coil_dropout_probability,
                min_coils=config.coil_dropout_min_coils,
            )
        )
    if not train and config.coil_eval_keep is not None:
        transforms.append(
            build_transform(
                "coil_subset",
                keep=config.coil_eval_keep,
                reference=config.coil_eval_keep_reference,
            )
        )


def _append_coil_whitening(transforms: list, config: TransformChainConfig) -> None:
    """Append ``coil_whitening`` at the chain head, before the k-space normalisation.

    ``Sigma`` is in raw units, so whitening must precede the percentile divide (and its
    log1p) for the noise std after it to be ``1 / kspace_scale``. A ``coil_whitening``
    entry under ``data.processing.transforms`` would run after both, so it raises.
    """
    if any(name == "coil_whitening" for name, _ in config.extra_transforms):
        raise ValueError(
            "coil_whitening is mounted by data.coils.whitening, at the chain head; remove "
            "the data.processing.transforms entry 'coil_whitening', which would run after "
            "the k-space normalisation."
        )
    if not config.coil_whitening_enabled:
        return
    transforms.append(
        build_transform(
            "coil_whitening",
            source=config.coil_whitening_source,
            dataset_type=config.dataset_type,
        )
    )


def _append_no_coil_layout(transforms: list, config: TransformChainConfig) -> None:
    """``none``, served combined (``rss``, ``magnitude``) or compressed at the head (``svd``)."""


def _append_complex_to_real(transforms: list, config: TransformChainConfig) -> None:
    """``flatten``: (C,H,W,D) complex to (2C,H,W,D) real channels."""

    transforms.append(PLANE.twin("ComplexToRealTransform")())


def _append_coil_combine(
    transforms: list, config: TransformChainConfig, *, method: str
) -> None:
    """``sense`` or ``rss_per_channel``: (C,H,W,D) complex to two real channels."""

    transforms.append(PLANE.twin("CoilCombineTransform")(method=method))


def _append_rss_image_combine(transforms: list, config: TransformChainConfig) -> None:
    """``rss_image`` before the mask, unless the combine has to follow the loader's masking."""
    if config.coil_plan.combine_after_mask:
        logger.debug("[COIL] rss_image deferred until after the physics masking")
        return

    transforms.append(
        PLANE.twin("CoilCombineTransform")(
            method="rss_image", channel_groups=config.coil_channel_groups
        )
    )


_COIL_LAYOUT_STEPS = {
    "none": _append_no_coil_layout,
    "svd": _append_no_coil_layout,
    "rss": _append_no_coil_layout,
    "magnitude": _append_no_coil_layout,
    "flatten": _append_complex_to_real,
    "sense": functools.partial(_append_coil_combine, method="sense"),
    "rss_per_channel": functools.partial(_append_coil_combine, method="rss_per_channel"),
    "rss_image": _append_rss_image_combine,
}


def _append_coil_layout(transforms: list, config: TransformChainConfig) -> None:
    """The coil step of the plan's mode that runs before the augmentations.

    Raises:
        ValueError: the mode is not one the schema accepts.
    """
    step = _COIL_LAYOUT_STEPS.get(config.coil_plan.mode)
    if step is None:
        raise unknown_coil_mode_error(config.coil_plan.mode)
    step(transforms, config)


def _append_rss_image_after_masking(
    transforms: list, config: TransformChainConfig
) -> None:
    """Append the deferred ``rss_image`` combine (``CoilPlan.combine_after_mask``).

    ``measured_kspace`` keeps the multi-coil measurement ``y`` under its own name for the
    consumers that read it; every other k-space key becomes an image.
    """
    if not config.coil_plan.combine_after_mask:
        return

    keys = sorted(set(COIL_COMBINE_KSPACE_KEYS) - {MEASURED_KSPACE_KEY})
    transforms.append(
        PLANE.twin("CoilCombineTransform")(
            method="rss_image", keys=keys, channel_groups=config.coil_channel_groups
        )
    )
    logger.debug("[COIL] CoilCombineTransform (rss_image) after masking, keys=%s", keys)


def _append_kept_measurement_check(
    transforms: list, config: TransformChainConfig
) -> None:
    """Validation chain only: check y, mask and maps share one acquisition grid.

    The settings refuse the knob where the loader builds no mask (``loader_mask_rules``).
    """
    if config.keep_measurement == "off":
        return

    transforms.append(PLANE.twin("KeptMeasurementCheck")())
