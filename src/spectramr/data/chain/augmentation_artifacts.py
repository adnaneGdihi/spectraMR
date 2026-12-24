"""Artifact stages of :class:`TorchIOAugmentationFactory` (ghosting, spike, anisotropy, B0)."""

from spectramr.config.schemas.augmentation import AugmentationConfigSchema
from spectramr.data.plane_spec.chain_classes import PLANE

# Subject keys holding the ground truth (``mri`` aliases ``target``). Degradations
# apply to ``input`` only: TorchIO draws intensity parameters per image, so
# leaving the target in corrupts the clean label and decouples it from the input.
_TARGET_KEYS = ("target", "mri")


def artifact_transforms(
    config: AugmentationConfigSchema, degrade: dict
) -> list:
    """Ghosting, spike, anisotropy and B0 distortion, in the factory's order."""
    tio = PLANE.stock
    transforms = []
    if config.enable_ghosting:
        # Restrict ghosting to in-plane axes (0, 1)
        axes = tuple(config.ghosting_axes) if config.ghosting_axes else (0, 1)
        transforms.append(
            tio.RandomGhosting(
                num_ghosts=config.num_ghosts,
                axes=axes,
                intensity=config.ghosting_intensity,
                **degrade,
            )
        )

    if config.enable_spike:
        transforms.append(
            # TorchIO reads a bare int d as a draw from 0..d; the pair makes the count exact.
            tio.RandomSpike(
                num_spikes=(config.num_spikes, config.num_spikes),
                intensity=config.spike_intensity,
                **degrade,
            )
        )

    if config.enable_anisotropy:
        # Restrict anisotropy to in-plane axes or handle 2D properly
        # For 2D slices, anisotropy usually doesn't make sense unless it's within the slice.
        # We use only (0, 1) to avoid the axis 2 warning.
        transforms.append(
            tio.RandomAnisotropy(
                axes=(0, 1),
                downsampling=config.anisotropy_downsampling,
                **degrade,
            )
        )

    if config.enable_b0_distortion:
        transforms.append(
            PLANE.twin("RandomB0Distortion")(
                max_displacement=config.b0_max_displacement,
                p=config.b0_prob,
                exclude=_TARGET_KEYS,
            )
        )
    return transforms
