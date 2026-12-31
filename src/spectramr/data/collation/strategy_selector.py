"""Centralized collation strategy selection logic.

This module handles strategy selection for data batch collation.
Replaces hardcoded selection logic in builders with a single source of truth.

Author: spectraMR Team
Date: 2026-02-15
"""

import logging

from spectramr.config.schemas.collation import CollationConfigSchema
from spectramr.config.schemas.data.collation_compatibility import (
    COLLATION_COMPATIBILITY,
    refuse_incompatible_collation,
)

logger = logging.getLogger(__name__)

__all__ = ["CollationStrategySelector", "loader_collation"]


#: Loader roles. Only "train" reads ``train_unequal_extents``; validation un-pads
#: its batches (``split_padded_batches``), so it always pads.
_ROLES = ("train", "val")


def _unequal_extent_mode(config, role: str) -> str:
    return config.train_unequal_extents if role == "train" else "pad"


def _image_kwargs(config, enable_slab_mode, patch_size, role) -> dict:
    kwargs = {
        "padding_mode": config.padding_mode,
        "padding_value": config.padding_value,
        "allow_variable_shapes": config.allow_variable_shapes,
    }
    # Auto-derive squeeze_depth if not specified by user
    if config.squeeze_depth_dim is None:
        # Squeeze depth dimension if patch_size[-1] == 1 (2D data)
        squeeze_depth = patch_size[-1] == 1 if patch_size and len(patch_size) == 3 else False
    else:
        # User explicitly specified squeeze behavior
        squeeze_depth = config.squeeze_depth_dim
    kwargs["squeeze_depth_dim"] = squeeze_depth
    # ImageCollateStrategy uses this in the final NaN check; forward the wired YAML knob
    # (collation.validate_nans) so validate_nans=False passes NaNs through unchanged
    # instead of replacing them with zeros.
    kwargs["validate_nans"] = config.validate_nans
    kwargs["on_unequal_extent"] = _unequal_extent_mode(config, role)
    return kwargs


def _slab_kwargs(config, enable_slab_mode, patch_size, role) -> dict:
    # SlabCollateStrategy fixes both itself (pads to the batch's shape and keeps depth for
    # its own flatten), so passing them raised "multiple values" at loader build. A config
    # that asks for the opposite is refused rather than ignored.
    if config.allow_variable_shapes:
        raise ValueError(
            "collation.allow_variable_shapes=true is not supported by the 'slab' "
            "strategy, which always pads to the batch's shape."
        )
    if config.squeeze_depth_dim:
        raise ValueError(
            "collation.squeeze_depth_dim=true is not supported by the 'slab' "
            "strategy, which keeps depth for its own channel flatten."
        )
    kwargs = {"padding_mode": config.padding_mode, "padding_value": config.padding_value}
    if enable_slab_mode:
        # Was the literal "middle" -- an advertised three-value knob (middle/flatten/keep)
        # with no config route, so no arm could pick (B6). Default unchanged.
        kwargs["target_mode"] = config.slab_target_mode
        kwargs["flat_input"] = True  # Flatten depth to channels
    kwargs["validate_nans"] = config.validate_nans
    kwargs["on_unequal_extent"] = _unequal_extent_mode(config, role)
    return kwargs


#: Strategy name -> the builder of its ``__init__`` kwargs. A strategy not listed takes none.
_STRATEGY_KWARGS = {"image": _image_kwargs, "slab": _slab_kwargs}


class CollationStrategySelector:
    """Centralized selector for collation strategy based on user config and data type.

    This class encapsulates all logic for choosing which collation strategy to use
    when creating data loaders. It provides:

    1. User choice override (explicit config.collation.strategy)
    2. Auto-selection based on dataset_type and enable_slab_mode
    3. Compatibility validation with warnings
    4. Parameter derivation (squeeze_depth from patch_size)
    5. Transparent logging of all decisions

    Benefits:
        - Single source of truth for collation selection
        - Testable in isolation (no builder dependencies)
        - Consistent selection across train/val/test
        - User-configurable with sensible auto-selection fallback

    Example Usage:
        ```python
        from spectramr.config.schemas.collation import CollationConfigSchema
        from spectramr.data.collation.strategy_selector import CollationStrategySelector
        from spectramr.data.collation import CollateStrategyFactory

        config = CollationConfigSchema(strategy="image", padding_mode="zeros")

        strategy_name, kwargs = CollationStrategySelector.select_strategy(
            config=config,
            dataset_type="kspace",
            enable_slab_mode=False,
            patch_size=(256, 256, 1),
        )

        # strategy_name = "image"
        # kwargs = {"padding_mode": "zeros", "squeeze_depth_dim": True, ...}

        strategy = CollateStrategyFactory.create(strategy_name, **kwargs)
        ```
    """

    # Auto-selection mapping: dataset_type → strategy_name
    # Used ONLY when user doesn't explicitly specify strategy
    AUTO_SELECT_MAP = {
        "kspace": "image",  # K-space data uses image collation
        "image": "image",  # 2D images
        "nifti": "image",  # 3D NIfTI volumes
        "nifti_paired": "image",  # Paired NIfTI for translation
        "contrast_aware_paired": "image",  # Paired with per-contrast normalization
        "npy_slice": "image",  # Pre-paired numpy slices
        "m4raw": "image",  # M4Raw k-space
        "dicom": "image",  # DICOM series
        "synthetic": "image",  # Synthetic data
        # E1/E2/E5 + Phase-4 families — all return input/target tio.Subjects
        # (same contract as nifti_paired), so they collate with "image" rather
        # than silently falling through to "robust" (pitfall #9).
        "bart_kspace": "image",  # BART .cfl/.hdr non-Cartesian k-space (E2)
        "ismrmrd_kspace": "image",  # ISMRMRD measured-trajectory k-space
        "bids_paired": "image",  # BIDS low/high-field paired NIfTI (E5)
        "png_paired": "image",  # Paired-PNG super-resolution (brats_sr)
        "field_ref": "image",  # NIfTI B0/B1 field-reference
        "oracle_bssfp": "image",  # Phase-cycled bSSFP + real Hz B0
        "mrixfields": "image",  # MRIxFields multi-field paired translation
        "quantitative": "image",  # qMRI parameter-map regression (Phase 4b)
        "cine": "image",  # Cine 4D (Phase 4c)
        "pde_synthetic": "image",  # PDE operator benchmarks (Burgers/Darcy)
        "preprocessed": "image",  # *_image/ preprocessing trees
        "flow_synthetic": "flow",  # complex k-space slice dicts, stacked as-is
        "noncartesian_samples": "flow",  # the same strict stacking of dicts
        "solver_items": "flow",
        "scanner_twin": "flow",
        # Canonical types that collate through the robust path today; named
        # here so an unknown type raises instead of reaching the fallback.
        "fmri": "robust",
        "m4raw_triplet": "robust",
    }

    @staticmethod
    def _assert_vocabularies_agree() -> None:
        """COLLATION_COMPATIBILITY and the factory must name the same strategies.

        They are two tables for one concept and the permissive one is consulted
        first, so a name present here and absent there passes validation and
        then dies in construction — which is exactly how "universal" survived
        (A8). Called at selection time, so the check runs on the live path
        rather than only under test.
        """
        from spectramr.data.collation.strategies import CollateStrategyFactory

        buildable = set(CollateStrategyFactory.STRATEGIES)
        advertised = set(COLLATION_COMPATIBILITY)

        # THREE vocabularies, not two. The schema `Literal` is what a YAML is
        # validated against, and it kept advertising "universal" after this map
        # and the factory had both dropped it -- so the check below passed while
        # a schema-legal arm would still have died in construction. That is the
        # exact hole this guard exists to close, one layer up.
        import typing

        from spectramr.config.schemas.collation import CollationConfigSchema

        declared = {
            a
            for a in typing.get_args(
                typing.get_args(CollationConfigSchema.model_fields["strategy"].annotation)[0]
            )
            if isinstance(a, str)
        }
        if declared - buildable:
            raise ValueError(
                f"Collation strategies accepted by CollationConfigSchema but "
                f"not constructible by CollateStrategyFactory: "
                f"{sorted(declared - buildable)}. A schema-legal value that "
                "cannot be built passes config validation and then fails at "
                "construction (non-negotiable #8)."
            )
        if advertised - buildable:
            raise ValueError(
                f"Collation strategies advertised in COLLATION_COMPATIBILITY but not "
                f"constructible by CollateStrategyFactory: "
                f"{sorted(advertised - buildable)}. Register the class, or drop "
                "the entry — an advertised name that cannot be built passes "
                "validation and fails at construction."
            )

    @staticmethod
    def select_strategy(
        config: CollationConfigSchema,
        dataset_type: str,
        enable_slab_mode: bool = False,
        patch_size: tuple[int, int, int] | None = None,
        role: str = "val",
    ) -> tuple[str, dict]:
        """Select collation strategy based on user config and auto-selection rules.

        Selection priority:
            1. User-specified config.strategy (highest priority)
            2. Auto-select "slab" if enable_slab_mode=True
            3. Auto-select from dataset_type using AUTO_SELECT_MAP

        Args:
            config: CollationConfigSchema with user choices
            dataset_type: Type of dataset (e.g., "kspace", "image", "nifti")
            enable_slab_mode: Whether 2.5D slab mode is enabled (overrides auto-select)
            patch_size: 3D patch size tuple (W, H, D) for auto-squeeze derivation
            role: "train" or "val" — the loader the collate serves. A train
                collate takes ``config.train_unequal_extents``; val always pads.

        Returns:
            Tuple of (strategy_name, strategy_kwargs):
                - strategy_name: Name of collation strategy to use
                - strategy_kwargs: Dict of __init__ parameters for strategy instantiation

        Raises:
            ValueError: If the user-specified strategy is invalid, or the
                dataset_type has no auto-selection entry.

        Example:
            >>> config = CollationConfigSchema(strategy=None)  # Auto-select
            >>> strategy, kwargs = CollationStrategySelector.select_strategy(
            ...     config=config,
            ...     dataset_type="kspace",
            ...     enable_slab_mode=False,
            ...     patch_size=(256, 256, 1),
            ... )
            >>> print(strategy)
            'image'
            >>> print(kwargs)
            {'padding_mode': 'zeros', 'squeeze_depth_dim': True, ...}
        """
        if role not in _ROLES:
            raise ValueError(f"Unknown collate role {role!r}; valid: {list(_ROLES)}.")
        # The two strategy vocabularies must agree before either is trusted.
        CollationStrategySelector._assert_vocabularies_agree()

        # STEP 1: User explicitly specified strategy? (highest priority)
        if config.strategy is not None:
            strategy = config.strategy
            if config.log_strategy_selection:
                logger.info(
                    f"[CollationStrategySelector] User-specified strategy: '{strategy}' "
                    f"(dataset_type='{dataset_type}')"
                )

            # Validate compatibility — raises on an incompatible pair (A13).
            refuse_incompatible_collation(strategy, dataset_type)
        else:
            # STEP 2: Auto-select based on slab_mode first (overrides dataset_type)
            if enable_slab_mode:
                strategy = "slab"
                if config.log_strategy_selection:
                    logger.info(
                        f"[CollationStrategySelector] Auto-selected 'slab' "
                        f"(enable_slab_mode=True, dataset_type='{dataset_type}')"
                    )
            else:
                # STEP 3: Auto-select from dataset_type
                strategy = CollationStrategySelector.AUTO_SELECT_MAP.get(dataset_type)
                if strategy is None:
                    raise ValueError(
                        f"No collation strategy is registered for dataset_type "
                        f"{dataset_type!r}; the auto-selection table has no entry for "
                        "it. Add it to AUTO_SELECT_MAP or set data.collation.strategy."
                    )
                if config.log_strategy_selection:
                    logger.info(
                        f"[CollationStrategySelector] Auto-selected '{strategy}' "
                        f"for dataset_type='{dataset_type}'"
                    )

        # STEP 4: Build strategy __init__ kwargs
        kwargs = CollationStrategySelector._build_strategy_kwargs(
            strategy=strategy,
            config=config,
            enable_slab_mode=enable_slab_mode,
            patch_size=patch_size,
            role=role,
        )

        if config.log_strategy_selection:
            logger.info(
                f"[CollationStrategySelector] Final selection: "
                f"strategy='{strategy}', kwargs={kwargs}"
            )

        return strategy, kwargs

    @staticmethod
    def _build_strategy_kwargs(
        strategy: str,
        config: CollationConfigSchema,
        enable_slab_mode: bool,
        patch_size: tuple[int, int, int] | None,
        role: str = "val",
    ) -> dict:
        """Build __init__ kwargs for strategy instantiation.

        Builds parameters based on:
            1. User config (padding_mode, padding_value, etc.)
            2. Auto-derivation (squeeze_depth from patch_size)
            3. Strategy-specific requirements

        Args:
            strategy: Strategy name
            config: CollationConfigSchema with user parameters
            enable_slab_mode: Whether slab mode is enabled
            patch_size: 3D patch size tuple for squeeze derivation

        Returns:
            Dict of kwargs to pass to CollateStrategyFactory.create()

        Example:
            >>> kwargs = CollationStrategySelector._build_strategy_kwargs(
            ...     strategy="image",
            ...     config=CollationConfigSchema(padding_mode="zeros"),
            ...     enable_slab_mode=False,
            ...     patch_size=(256, 256, 1),
            ... )
            >>> print(kwargs)
            {
                'padding_mode': 'zeros',
                'padding_value': 0.0,
                'allow_variable_shapes': False,
                'squeeze_depth_dim': True,  # Auto-derived from patch_size
                'validate_nans': True,
                'on_unequal_extent': 'pad',  # 'val' role; 'train' reads train_unequal_extents
            }
        """
        build = _STRATEGY_KWARGS.get(strategy)
        if build is None:
            return {}
        return build(config, enable_slab_mode, patch_size, role)


def loader_collation(data_config, role: str, resolved_patch=None) -> tuple[str, dict]:
    """The strategy name and kwargs of a ``role`` loader; the leaf builder and the plane call it.

    ``resolved_patch`` is the run's planned loader patch, read only where the patch is ``auto``.
    """
    from spectramr.data.plane_spec.patch_plan import declared_patch_size

    sampling = data_config.sampling
    if sampling.patch_size == "auto" and resolved_patch is not None:
        patch_size = tuple(int(v) for v in resolved_patch)
    else:
        patch_size = declared_patch_size(sampling, "collation")
    return CollationStrategySelector.select_strategy(
        config=data_config.collation,
        dataset_type=data_config.dataset_type,
        enable_slab_mode=sampling.enable_slab_mode,
        patch_size=patch_size,
        role=role,
    )
