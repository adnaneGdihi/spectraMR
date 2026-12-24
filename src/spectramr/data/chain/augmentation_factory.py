"""Augmentation factory for MRI data, built from the plane classes.

Creates comprehensive augmentation pipelines optimized for medical imaging.
Includes geometric, intensity, and MRI-specific artifact simulations.
"""

import logging
import math
from typing import Any

from spectramr.config.schemas.augmentation import AugmentationConfigSchema
from spectramr.data.chain.augmentation_artifacts import (
    _TARGET_KEYS,
    artifact_transforms,
)
from spectramr.data.chain.augmentation_geometric import geometric_transforms
from spectramr.data.chain.augmentation_groups import fold_one_of_groups
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.signal_domain import is_complex_kspace_input

logger = logging.getLogger(__name__)

# Artifact augmentations model a real magnitude image; undefined on complex k-space.
_MAGNITUDE_ONLY_ARTIFACTS = (
    "enable_ghosting",
    "enable_spike",
    "enable_anisotropy",
    "enable_b0_distortion",
)


class TorchIOAugmentationFactory:
    """Builds TorchIO transform pipelines from configuration.

    Supports:
    - Geometric: flip, rotation, elastic deformation
    - Intensity: gamma, contrast, brightness, noise
    - MRI-Specific: bias field, motion, blur, Rician noise
    """

    @staticmethod
    def build(
        config: AugmentationConfigSchema,
        dataset_type: str = "image",
        *,
        coil_processing_mode: str = "none",
        coil_combine_pending: bool = False,
        declared_output: str | None = None
    ) -> Any:
        """Build augmentation pipeline from config.

        Args:
            config: AugmentationConfigSchema with enabled transforms
            dataset_type: The experiment's ``dataset_type`` (e.g. ``"image"``,
                ``"kspace"``).  When the data is complex-valued, spatial
                transforms that call ``tensor.min()`` are automatically
                skipped to prevent ``RuntimeError: min_all not implemented
                for ComplexFloat``.
            coil_processing_mode: The arm's coil mode; ``rss_image`` makes the data real.
            coil_combine_pending: Whether the ``rss_image`` combine runs after this chain.
            declared_output: ``data.domain.output``; a k-space value means complex data.

        Returns:
            tio.Compose pipeline or None if disabled
        """
        if not config.enabled:
            return None

        # Complex-ness has one owner: signal_domain. TorchIO spatial transforms call
        # tensor.min()/max(), which ComplexFloat lacks, and warping k-space directly is
        # physically incorrect (warp in image domain, then re-compute k-space).
        is_complex = is_complex_kspace_input(
            dataset_type,
            coil_processing_mode,
            coil_combine_pending=coil_combine_pending,
            declared_output=declared_output,
        )
        if is_complex:
            artifacts = [f for f in _MAGNITUDE_ONLY_ARTIFACTS if getattr(config, f)]
            if artifacts:
                raise ValueError(
                    f"{artifacts} model a real magnitude image and cannot run on "
                    f"dataset_type={dataset_type!r} (complex k-space); disable them for this arm."
                )

        stock, twin = PLANE.stock, PLANE.twin
        transforms = []
        prob = config.probability
        degrade = {"p": prob, "exclude": _TARGET_KEYS}

        # =====================================================================
        # 1. Geometric Transforms
        # =====================================================================

        transforms.extend(geometric_transforms(config, dataset_type, is_complex))

        # =====================================================================
        # 2. Intensity Transforms
        # =====================================================================
        # Gamma exponentiates, contrast pivots on a real mean, and Rician noise
        # is a magnitude model: none is defined on a complex tensor, so the whole
        # photometric block is skipped at once for complex dataset types.  This
        # guard is the sole owner of that decision — the adapters in
        # ``intensity_augmentation`` do not re-check it (non-negotiable 17).
        intensity_flags = (
            config.enable_gamma,
            config.enable_brightness,
            config.enable_contrast,
            config.enable_noise,
            config.enable_bias_field,
            config.enable_rician_noise,
            config.enable_motion_blur,
            config.enable_blur,
        )
        skip_intensity = is_complex and any(intensity_flags)
        if skip_intensity:
            logger.info(
                "[AUGMENTATION] Skipping all intensity augmentations for "
                f"dataset_type='{dataset_type}' — gamma/contrast/Rician noise "
                "are magnitude-image models and are undefined on complex tensors"
            )

        if config.enable_gamma and not skip_intensity:
            # TorchIO draws beta ~ U(a, b) and applies gamma = exp(beta), so
            # the schema's `gamma_range` (stated in gamma) must be log-ed on the
            # way in.  Passing (0.8, 1.2) straight through would silently request
            # gamma in (2.23, 3.32) — a far harsher remap than the arm declared.
            gamma_min, gamma_max = config.gamma_range
            transforms.append(
                stock.RandomGamma(
                    log_gamma=(math.log(gamma_min), math.log(gamma_max)),
                    **degrade,
                )
            )

        if config.enable_brightness and not skip_intensity:
            transforms.append(
                twin("RandomBrightness")(
                    brightness_range=config.brightness_range,
                    **degrade,
                )
            )

        if config.enable_contrast and not skip_intensity:
            transforms.append(
                twin("RandomContrast")(
                    contrast_range=config.contrast_range,
                    **degrade,
                )
            )

        if config.enable_noise and not skip_intensity:
            # Gaussian noise; `enable_rician_noise` below is the magnitude model.
            transforms.append(stock.RandomNoise(std=config.noise_std, **degrade))

        # =====================================================================
        # 3. MRI-Specific Augmentations
        # =====================================================================

        if config.enable_bias_field and not skip_intensity:
            transforms.append(
                stock.RandomBiasField(
                    coefficients=config.bias_field_coefficients,
                    **degrade,
                )
            )

        if config.enable_rician_noise and not skip_intensity:
            transforms.append(
                twin("RandomRicianNoise")(
                    noise_level=config.rician_noise_level,
                    **degrade,
                )
            )

        if config.enable_motion_blur and not skip_intensity:
            transforms.append(
                twin("RandomMotionBlur")(
                    motion_intensity=config.motion_blur_intensity,
                    **degrade,
                )
            )

        if config.enable_blur and not skip_intensity:
            transforms.append(stock.RandomBlur(std=config.blur_std, **degrade))

        transforms.extend(artifact_transforms(config, degrade))

        # =====================================================================
        # 4. Advanced Transforms (if implemented)
        # =====================================================================

        # DEFERRED, not unimplemented: the two k-space acceleration-augmentation
        # knobs (issue #1407) are declared by 112 / 15 arms under
        # experiments/inprogress/ and set true by none.  Wiring them needs
        # fft_ops.fft2c rather than raw torch.fft (non-negotiable 2) and makes
        # `input_prepared` diverge from the arm's DECLARED acceleration, which
        # the snapshot provenance must then report (non-negotiable 14).  That is
        # the physics lane, not this factory.
        #
        # Their names are deliberately NOT spelled here: the schema-key
        # consumption index (tools/audit/schema_key_consumption.py) is a raw
        # identifier regex over *.py with no comment stripping, so naming a dead
        # knob in a comment scores it "consumed" and silently launders it out of
        # the dead-knob ratchet.  Issue #1409.
        # Mixup/CutMix are batch-level operations, not per-sample

        transforms = fold_one_of_groups(transforms, config.transforms, stock)

        if not transforms:
            return None

        return stock.Compose(transforms)


__all__ = ["TorchIOAugmentationFactory"]
