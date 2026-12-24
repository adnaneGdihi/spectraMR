"""The physics slot of the transform chain, and the k-space sync and image bridge around it."""

import functools
import logging
from typing import Any

from spectramr.config.schemas.loader_mask_rules import loader_masks_lines
from spectramr.data.chain.chain_config import TransformChainConfig
from spectramr.data.plane_spec.chain_classes import PLANE
from spectramr.data.signal_domain import is_complex_kspace_input
from spectramr.infrastructure.physics.trajectories import NON_CARTESIAN_TRAJECTORIES

logger = logging.getLogger(__name__)


def _refuse_mask_over_complex_coils(config: TransformChainConfig) -> None:
    """Raise where the ``kspace`` loader hands the line mask complex coils, not Re/Im pairs.

    Raised at build, so ``spectramr audit`` reports it; the stage itself sees a dtype only at the
    first item. The M4Raw loader interleaves in every coil mode, so only ``kspace`` can do this.
    """
    plan = config.coil_plan
    if config.dataset_type != "kspace" or plan.mode != "none" or plan.axes[3] != "complex":
        return
    raise ValueError(
        "data.dataset_type 'kspace' with coil processing 'none' serves complex coils, and the "
        f"loader's Cartesian mask (undersampling.base_acceleration={config.acceleration}) reads "
        "real/imaginary pairs. Declare physics.coil_processing.output "
        "{domain: kspace, channels: real_interleaved}, or a coil compression or combination."
    )


def _build_physics_transform(
    config: TransformChainConfig
) -> Any:
    """Build physics transform based on trajectory type.

    Dispatches to Non-Cartesian simulation if trajectory is spiral/radial.
    """
    twin_on = config.digital_twin_apply and config.digital_twin_config is not None
    if config.sampling_pattern is not None and (
        twin_on
        or config.trajectory_type != "cartesian"
        or not loader_masks_lines(config.acceleration)
    ):
        raise ValueError(
            f"undersampling.sampling_pattern={config.sampling_pattern!r} is read only by the "
            f"Cartesian loader mask, which this route (trajectory={config.trajectory_type!r}, "
            f"acceleration={config.acceleration}, digital_twin={bool(twin_on)}) does not build."
        )
    if config.keep_measurement == "acquired":
        # An acquired file is its own measurement; config_for_inference refused the twin.
        return PLANE.twin("AcquiredMeasurement")(config.phase_encode_axis)
    # Transversal Digital-Twin degradation takes the physics slot when
    # opted in (produces input=corrupted, target=clean), independent of
    # trajectory. VF strategies leave this off (they corrupt internally).
    if twin_on:
        from spectramr.data.plane_spec.pe_layout import pe_axis_of_plane_dim
        from spectramr.infrastructure.physics.digital_twin.provider import TwinProvider
        from spectramr.infrastructure.physics.digital_twin.simulator import DigitalTwinSimulator

        if config.phase_encode_axis is None:
            raise ValueError(
                "physics.digital_twin.apply_as_transform needs data.acquisition.phase_encode_axis: "
                "undeclared, the twin degrades dim -1 (W), the M4Raw readout. Declare the axis."
            )

        im_size = tuple(config.patch_size[:2])
        # The transform corrupts whole slices before patching, so other sizes follow the data.
        simulator = TwinProvider(
            functools.partial(
                DigitalTwinSimulator.from_config,
                config.digital_twin_config,
                field_strength_t=config.digital_twin_field_strength_t,
                phase_encode_axis=config.phase_encode_axis,
            ),
            size=im_size,
        )
        logger.info(
            "[PHYSICS] Injecting transversal DigitalTwinDegradation "
            f"(im_size={im_size}, degradation_only="
            f"{config.digital_twin_degradation_only})"
        )
        pe_axis, pe_axis_source = pe_axis_of_plane_dim(config.phase_encode_axis)
        return PLANE.twin("DigitalTwinDegradation")(
            simulator,
            degradation_only=config.digital_twin_degradation_only,
            pe_axis=pe_axis,
            pe_axis_source=pe_axis_source,
            run_seed=config.run_seed,
        )

    # No trajectory: image-domain data only.
    if config.trajectory_type is None:
        logger.info(
            "[PHYSICS] trajectory_type=None → Skipping k-space generation (image-domain only)"
        )
        return PLANE.twin("_NoOpTransform")()

    # Routes the same tuple the config validates against, so no accepted name falls through.
    if config.trajectory_type in NON_CARTESIAN_TRAJECTORIES:
        im_size = config.patch_size[:2] if config.patch_size else None

        # Log the injection
        logger.info(
            f"[PHYSICS] Injecting Non-Cartesian Simulation: {config.trajectory_type} "
            f"(x{config.acceleration})"
        )

        return PLANE.twin("NonCartesianSimulationTransform")(
            pattern=config.trajectory_type,
            im_size=im_size,
            acceleration=config.acceleration,
            # Augmentation config might have noise settings, for now default
            enable_noise=False,
            nufft_backend=config.nufft_backend,
        )

    # For Cartesian trajectories, return a no-op transform
    # Physics masking is handled by PhysicsSynchronization or Logic elsewhere
    if config.trajectory_type and config.trajectory_type != "cartesian":
        # Guard: a name added to TRAJECTORY_TYPES but not routed above fails here, not as a NoOp.
        raise ValueError(
            f"[PHYSICS] trajectory_type={config.trajectory_type!r} is accepted but "
            f"has no simulation path. Add it to NON_CARTESIAN_TRAJECTORIES and to "
            f"trajectory_dispatch.get_trajectory, or remove it from TRAJECTORY_TYPES."
        )
    # [SSOT] If acceleration is 1 (default), use key rename transform (no masking).
    # The actual masking is done by training strategies (e.g., DiffusionTrainingStrategy).
    if not loader_masks_lines(config.acceleration):
        logger.info(
            "[PHYSICS] Data-loader acceleration=1 (KSpaceToInput). Dynamic masking by strategy."
        )
        return PLANE.twin("_KSpaceToInputTransform")()
    else:
        _refuse_mask_over_complex_coils(config)
        # The realised factor depends on the line count, which is unknown until
        # the first subject arrives, so the transform logs it per shape (#2382).
        logger.info(
            f"[PHYSICS] Injecting Cartesian PhysicsInformedMasking "
            f"(declared acc={config.acceleration}x over the non-ACS lines, "
            f"cf={config.center_fraction}; realised R = N/sampled lines is lower, "
            f"logged per line count and recorded as 'realised_acceleration')"
        )
        return PLANE.twin("PhysicsInformedMasking")(
            acceleration=config.acceleration,
            center_fraction=config.center_fraction,
            validate_shapes=True,
            mask_direction=config.mask_direction,
            phase_encode_axis=config.phase_encode_axis,
            sampling_pattern=config.sampling_pattern,
        )


def _append_physics_sync(
    transforms: list,
    config: TransformChainConfig,
    has_augmentations: bool
) -> None:
    """Append ``kspace = fft2c(input)`` on augmented image-domain inputs, in both chains.

    One predicate for train and val, so ``kspace`` means the same thing on both
    sides. Where the input is complex k-space it is skipped: ``input`` IS the
    k-space there, and syncing from it would apply a second forward FFT (A4).
    An ``rss_image`` arm whose combine has already run serves a magnitude image
    and is synced.
    """
    if not has_augmentations:
        return
    if is_complex_kspace_input(
        config.dataset_type,
        config.coil_plan.mode,
        coil_combine_pending=config.coil_plan.combine_after_mask,
        declared_output=config.output_domain,
    ):
        logger.debug(
            "[PHYSICS] PhysicsSynchronization skipped: %r serves complex k-space.",
            config.dataset_type,
        )
        return
    transforms.append(PLANE.twin("PhysicsSynchronization")(source_key="input"))
    logger.debug("[PHYSICS] PhysicsSynchronization: kspace = fft2c(input), interleaved")


def _append_image_undersampling(
    transforms: list, config: TransformChainConfig
) -> None:
    """Append the retrospective image→k-space undersampling transform (opt-in).

    Bridges a fully-sampled image corpus to a k-space-acceleration recon task:
    ``data.image_undersampling: true`` synthesises an aliased ``input`` from
    the full ``input`` via fft2c → Cartesian mask → ifft2c (physics SSOT).
    Off by default → kspace arms are untouched (zero blast radius).
    """
    if not config.image_undersampling:
        return
    transforms.append(
        PLANE.twin("RetrospectiveImageUndersampling")(
            acceleration=float(config.acceleration),
            center_fraction=float(config.center_fraction),
        )
    )
    logger.info(
        f"[IMAGE-UNDERSAMPLING] retrospective k-space bridge @ R="
        f"{float(config.acceleration):.1f}x, ACS={float(config.center_fraction):.2f}"
    )
