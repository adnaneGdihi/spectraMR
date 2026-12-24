"""Geometric stage of :class:`TorchIOAugmentationFactory`."""

import logging

from spectramr.config.schemas.augmentation import AugmentationConfigSchema
from spectramr.data.plane_spec.chain_classes import PLANE

logger = logging.getLogger(__name__)

_MAX_SAFE_DISPLACEMENT = 15.0


def geometric_transforms(
    config: AugmentationConfigSchema,
    dataset_type: str,
    is_complex: bool
) -> list:
    """Flip, rotation and elastic deformation, in the factory's order."""
    tio = PLANE.stock
    transforms = []
    if config.enable_flip:
        # Default to (0, 1) for 2D images [H, W] in TorchIO (C, W, H, D)
        # TorchIO axes: 0=W, 1=H, 2=D.
        # If D=1 (2D), axes should be (0, 1).
        axes = tuple(config.flip_axes) if config.flip_axes else (0, 1)
        flip_prob = config.prob_flip
        transforms.append(tio.RandomFlip(axes=axes, p=flip_prob))

    if config.enable_rotation:
        if is_complex:
            logger.info(
                "[AUGMENTATION] Skipping RandomAffine (rotation) for "
                f"dataset_type='{dataset_type}' — incompatible with complex tensors"
            )
        else:
            rotate_prob = config.prob_rotate
            # Standard rotation in-plane (XY) for 2D.
            # TorchIO expects (min_a, max_a, min_b, max_b, min_c, max_c) for 3D.
            # We only rotate around the 3rd axis (D) to keep it in-plane for (W, H).
            rot_min, rot_max = config.rotation_range
            transforms.append(
                tio.RandomAffine(
                    degrees=(0, 0, 0, 0, rot_min, rot_max),
                    scales=0,
                    translation=0,
                    p=rotate_prob,
                )
            )

    if config.enable_elastic_deformation:
        if is_complex:
            logger.info(
                "[AUGMENTATION] Skipping RandomElasticDeformation for "
                f"dataset_type='{dataset_type}' — incompatible with complex tensors"
            )
        else:
            alpha = config.elastic_alpha
            # SAFETY CLAMP: Prevent TorchIO "folding may occur" warning.
            # TorchIO folding threshold = grid_spacing / 2 where:
            #   grid_spacing = image_bounds / (num_control_points - 2)
            # For 7 control points on a 181-pixel ULF NIfTI volume:
            #   spacing = 181 / (7-2) = 36.2,  threshold = 36.2 / 2 = 18.1
            # max_displacement MUST be ≤ threshold to avoid folding.
            # Clamp to 15.0 mm (safe for images ≥ 160 px with 7 CP).
            if alpha > _MAX_SAFE_DISPLACEMENT:
                logger.info(
                    f"[AUGMENTATION] Clamping elastic_alpha {alpha} → "
                    f"{_MAX_SAFE_DISPLACEMENT} to prevent grid folding "
                    f"(num_control_points=7, folding threshold ≈ "
                    f"image_dim / {(7 - 2) * 2} px)"
                )
                alpha = _MAX_SAFE_DISPLACEMENT

            # Restricted to 2D by setting num_control_points for depth to 4.
            # locked_borders=0 avoids the "identity transform" error that occurs
            # when num_control_points <= 2*locked_borders on any axis.
            transforms.append(
                tio.RandomElasticDeformation(
                    max_displacement=alpha,
                    num_control_points=(
                        7,
                        7,
                        4,
                    ),
                    locked_borders=0,
                    p=config.prob_elastic,
                )
            )
    return transforms
