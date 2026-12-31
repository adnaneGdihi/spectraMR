"""The unified data configuration: one source root plus one dataset type."""

from typing import Any, Literal

from pydantic import ConfigDict, field_validator, model_validator

from spectramr.config.schemas.strictness import DeadKeySchema

from spectramr.config.schemas.data.coil_knob_rules import (
    coil_map_knobs_are_read,
    coil_subset_sees_every_coil_key,
    coil_whitening_is_backed,
)
from spectramr.config.schemas.data.data_rules import (
    derived_modes,
    migrate_legacy_sizes,
    validate_collation_consistency,
    validate_contrast_aware_requirements,
    validate_val_whole_volume,
)
from spectramr.config.schemas.data.domain_rules import output_is_read_by_the_route
from spectramr.config.schemas.data.groups import group_balanced_is_backed
from spectramr.config.schemas.data.identity_rules import (
    check_split_strategy,
    fold_dataset_type,
    normalise_acquisition_axes,
)
from spectramr.config.schemas.data.mixed import check_mixed
from spectramr.config.schemas.data.modes import ModeConfigSchema
from spectramr.config.schemas.data.repetition_rules import (
    emit_alternate_input_needs_a_second_repetition,
    emit_heldout_repetitions_needs_repetitions,
    m4raw_route_refuses_svd,
    n2n_pairing_matches_its_target,
    triplet_route_serves_phase_aligned_mean,
)
from spectramr.config.schemas.data.root_fields_blocks import _DataBlockFields
from spectramr.config.schemas.data.root_fields_core import _DataCoreFields
from spectramr.config.schemas.data.root_fields_repetitions import _DataRepetitionFields
from spectramr.config.schemas.data.root_fields_target import _DataTargetFields
from spectramr.config.schemas.data.target_rules import (
    nex_fallback_is_read_only_under_leave_one_out,
    nex_shift_knobs_are_read,
    r2r_requires_a_linear_path_to_the_loss,
    slice_level_records_is_read_by_m4raw_only,
    target_composition_is_legal,
)
from spectramr.config.schemas.renames import (
    folded_input_keys,
    folded_input_paths,
    reject_renamed_keys,
)


class DataConfigSchema(_DataBlockFields, _DataRepetitionFields, _DataTargetFields, _DataCoreFields, DeadKeySchema):
    """The Unified Data Configuration.

    Design Philosophy:
    - 1 Path (`source.root`) to rule them all.
    - 1 Type (`dataset_type`) to define structure.
    - 1 Index (`source.index_path`) for massive datasets.

    ``dataset_type`` takes a name from :data:`CANONICAL_DATASET_TYPES` or a
    name registered in ``DATASET_REGISTRY``. A legacy spelling listed in
    :data:`DATASET_TYPE_ALIASES` is folded to its canonical name by the
    ``validate_dataset_type`` field-validator before dispatch; that table is the
    only list of accepted aliases.
    """

    model_config = ConfigDict(
        protected_namespaces=(),
        extra="ignore",  # DEAD_KEYS only
        frozen=True,
    )
    DEAD_KEYS = frozenset(
        {
            "acceleration",
            "center_fraction",
            "channels",
            "coil_sensitivity_source",
            "data_path",
            "data_type",
            "dataset_name",
            "enable_geometric_standardization",
            "ground_truth_folder",
            "input_domain",
            "input_hr_dir",
            "input_lr_dir",
            "limit_samples",
            "loader_strategy",
            "multicoil",
            "normalization",
            "phase",
            "preprocessing",
            "shape_spec",
            "slice_aware",
            "synthetic_samples",
            "target_is_complex",
            "transform_strategy",
            "use_complex",
            "val_batch_size",
            "volume_format",
        }
    )

    __folded_input_keys__ = folded_input_keys("data")
    __folded_input_paths__ = folded_input_paths("data")

    # Retired flat spellings: `reject_renamed_keys` raises on each, naming its canonical path.
    #
    # Without it a retired spelling is refused as an unknown key, and the message
    # does not say where the setting went.
    # The factories return untyped (cls, data) callables; pydantic accepts the
    # classmethod at runtime, and its protocol types cannot describe one built here.
    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("data"))  # type: ignore[arg-type]
    )
    # --- 2. The Geometry (Slicing & Patching) ---

    @model_validator(mode="before")
    @classmethod
    def migrate_legacy_sizes(cls, data: Any) -> Any:
        """Migrate legacy keys and inject M4Raw preset defaults."""
        return migrate_legacy_sizes(data)

    @model_validator(mode="after")
    def _target_composition_is_legal(self) -> "DataConfigSchema":
        """The input/target composition is one the M4Raw loader honours."""
        target_composition_is_legal(self)
        return self

    @model_validator(mode="before")
    @classmethod
    def _nex_fallback_is_read_only_under_leave_one_out(cls, data: Any) -> Any:
        """``nex_fallback`` is consumed only by the leave-one-out branch."""
        return nex_fallback_is_read_only_under_leave_one_out(data)

    @model_validator(mode="after")
    def _r2r_requires_a_linear_path_to_the_loss(self) -> "DataConfigSchema":
        """R2R decorrelation survives linear maps only."""
        r2r_requires_a_linear_path_to_the_loss(self)
        return self

    @model_validator(mode="after")
    def _output_is_read_by_the_route(self) -> "DataConfigSchema":
        """A preprocessed-only ``domain.output`` is refused on every other route."""
        output_is_read_by_the_route(self)
        return self

    @model_validator(mode="after")
    def _slice_level_records_is_read_by_m4raw_only(self) -> "DataConfigSchema":
        """``slice_level_records`` is consumed only by the m4raw route."""
        slice_level_records_is_read_by_m4raw_only(self)
        return self

    @model_validator(mode="after")
    def _mixed_sides_are_served_together(self) -> "DataConfigSchema":
        """``data.mixed`` pairs simulated scans with a real k-space route of one layout."""
        check_mixed(self)
        return self

    @model_validator(mode="after")
    def _nex_shift_knobs_are_read(self) -> "DataConfigSchema":
        """The shift store is read only by a registering run, and its policy only with a store."""
        nex_shift_knobs_are_read(self)
        return self

    @model_validator(mode="after")
    def _coil_map_knobs_are_read(self) -> "DataConfigSchema":
        """The precomputed-map and noise-fit knobs, refused where nothing reads them."""
        coil_map_knobs_are_read(self)
        return self

    @model_validator(mode="after")
    def _coil_whitening_is_backed(self) -> "DataConfigSchema":
        """Whitening mixes the physical coils, and ``scan`` reads Sigma from a store."""
        coil_whitening_is_backed(self)
        return self

    @model_validator(mode="after")
    def _coil_subset_sees_every_coil_key(self) -> "DataConfigSchema":
        """Coil dropout and ``eval_keep`` zero coils per key; the repetition stack is not one."""
        coil_subset_sees_every_coil_key(self)
        return self

    @model_validator(mode="after")
    def _emit_alternate_input_needs_a_second_repetition(self) -> "DataConfigSchema":
        """``emit_alternate_input`` is read by an m4raw split with an averaging target."""
        emit_alternate_input_needs_a_second_repetition(self)
        return self

    @model_validator(mode="after")
    def _emit_heldout_repetitions_needs_repetitions(self) -> "DataConfigSchema":
        """``emit_heldout_repetitions`` is read by the m4raw validation split only."""
        emit_heldout_repetitions_needs_repetitions(self)
        return self

    @model_validator(mode="after")
    def _triplet_route_serves_phase_aligned_mean(self) -> "DataConfigSchema":
        """``m4raw_triplet`` serves phase-aligned NEX averages only, so any other ``target_mode`` is refused."""
        triplet_route_serves_phase_aligned_mean(self)
        return self

    @model_validator(mode="after")
    def _m4raw_route_refuses_svd(self) -> "DataConfigSchema":
        """The M4Raw repetition dataset applies no SVD compression, so ``svd`` is refused at load time."""
        m4raw_route_refuses_svd(self)
        return self

    @model_validator(mode="after")
    def _n2n_pairing_matches_its_target(self) -> "DataConfigSchema":
        """``n2n_pairing`` is read by the m4raw single-contrast route and must match its ``target_mode``."""
        n2n_pairing_matches_its_target(self)
        return self

    # --- Validations ---
    @field_validator("acquisition_axes")
    @classmethod
    def validate_acquisition_axes(cls, value: list[str] | None) -> list[str] | None:
        """Reject an axis name the Axis enum does not define."""
        return normalise_acquisition_axes(value)

    @field_validator("dataset_type")
    @classmethod
    def validate_dataset_type(cls, value: str) -> str:
        """Lower-case ``value``, fold a legacy alias, and require a known or registered type."""
        return fold_dataset_type(value)

    @model_validator(mode="after")
    def validate_collation_consistency(self) -> "DataConfigSchema":
        """Validate collation configuration consistency with other data settings."""
        validate_collation_consistency(self)
        return self

    @model_validator(mode="after")
    def _val_whole_volume_is_read(self) -> "DataConfigSchema":
        """``sampling.val_whole_volume`` needs the slice-window NIfTI route."""
        validate_val_whole_volume(self)
        return self

    @model_validator(mode="after")
    def validate_split_strategy(self) -> "DataConfigSchema":
        """Validate split_strategy against required companion fields."""
        check_split_strategy(self)
        return self

    @model_validator(mode="after")
    def validate_contrast_aware_requirements(self) -> "DataConfigSchema":
        """Validate that ``contrast_aware_paired`` has required contrast configs."""
        validate_contrast_aware_requirements(self)
        return self

    @model_validator(mode="after")
    def _group_balanced_is_backed(self) -> "DataConfigSchema":
        """``sampling.group_balanced`` needs ``groups.required_axes`` and no meta-learning wrapper."""
        group_balanced_is_backed(self)
        return self

    # ── Phase 3: mode-dispatch helpers ──────────────────────────────────────

    @model_validator(mode="after")
    def derive_modes_from_legacy(self) -> "DataConfigSchema":
        """Backward-compat shim: populate ``modes.{train,val,infer,eval}`` from legacy fields."""
        new_modes = derived_modes(self)
        if new_modes is not None:
            # frozen model: the one internal mutation, kept here so the rule stays pure
            object.__setattr__(self, "modes", new_modes)
        return self

    def resolve_mode(
        self,
        mode: Literal["train", "val", "infer", "eval"],
    ) -> ModeConfigSchema:
        """Single public entry point for builders to read per-mode config.

        After ``derive_modes_from_legacy`` runs, ``self.modes.<mode>`` is
        always a fully-populated :class:`ModeConfigSchema`. This helper
        gives callers a typed, never-None handle keyed by mode string.

        Args:
            mode: One of ``"train"``, ``"val"``, ``"infer"``, ``"eval"``.

        Returns:
            The fully resolved :class:`ModeConfigSchema` for that mode.
        """
        cfg: ModeConfigSchema | None = getattr(self.modes, mode, None)
        if cfg is None:
            # Should be unreachable after derive_modes_from_legacy runs.
            # Surface loudly if invariant breaks (CLAUDE.md #9).
            raise RuntimeError(
                f"DataConfigSchema.modes.{mode} is None after "
                "derive_modes_from_legacy validator — invariant broken."
            )
        return cfg
