"""Dataset source blocks (prior loading, caching, dataset sources)."""

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from spectramr.config.schemas.strictness import DeadKeySchema

from ..renames import reject_renamed_keys


class PriorLoadingConfigSchema(BaseModel):
    """Configuration for loading priors from other models."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)
    enabled: bool = Field(default=False)
    source: str = Field(default="")
    checkpoint_path: str = Field(default="")
    freeze: bool = Field(default=True)


#: The CachingPolicy staging fields: accepted so existing YAMLs load, read by nothing.
_NOT_APPLIED = (
    "Declared, not applied: no code path reads it (data.staging owns staging). A run that sets "
    "it is stamped under declared_not_applied in its data provenance."
)


class CachingPolicy(DeadKeySchema):
    """The reader cache (``strategy``, ``ram_budget_mb``) and stamp-only staging fields.

    ``item_budget_mb``, ``item_policy``, ``device_item_budget_mb`` and ``readahead_batches`` set the
    extension's item tier, device item tier and read-ahead, and ``header_budget_mb`` what it keeps of
    file headers; each applies when the YAML declares it.
    ``ram`` keeps decoded compressed blocks in each reading process, up to ``ram_budget_mb`` MiB
    per process (``spectramr.data.readers.read_cache``). ``max_over_read_factor`` bounds what a
    shuffled plane pass may decode per item against what it uses while the cache cannot hold its
    working set (``plan::read_plan``). ``cache_dir``, ``staging_behavior`` and
    ``cleanup_trigger`` are read by nothing and stamped as declared-not-applied.
    """

    model_config = ConfigDict(protected_namespaces=(), extra="ignore", frozen=True)
    DEAD_KEYS = frozenset(
        {
            "dataset_type",
            "path",
        }
    )
    strategy: Literal["none", "ram", "disk"] = Field(default="none")
    ram_budget_mb: int = Field(default=512, ge=1, description="Reader cache MiB per process.")
    item_budget_mb: int = Field(
        default=0, ge=0, description="Decoded-item tier MiB per process (0: off)."
    )
    item_policy: Literal["belady", "lru"] = Field(
        default="belady", description="Eviction of the decoded-item tier."
    )
    device_item_budget_mb: int = Field(
        default=0, ge=0, description="Accelerator MiB for items a device-prefetched pass holds (0: off)."
    )
    readahead_batches: int = Field(
        default=0, ge=0, description="Loader batches whose items are hinted to the kernel (0: off)."
    )
    header_budget_mb: int = Field(
        default=64,
        ge=0,
        description=(
            "MiB per process for kept file headers (0: off). A DICOM folder of 176 slices takes about "
            "0.4 MiB; a shuffled pass over more folders than fit reads their headers again per item."
        ),
    )
    # 2.0 sits between the measured cases: one chunk per slice (1.0x, 34.5 ms per shuffled item)
    # and M4Raw column chunks (18x, 152.9 ms shuffled against 27.7 ms sequential).
    max_over_read_factor: float = Field(
        default=2.0,
        ge=1.0,
        allow_inf_nan=False,
        description=(
            "Largest decoded-over-used byte ratio a shuffled plane pass may have while the reader "
            "cache budget is below its working set; above it the build raises PlaneRefused."
        ),
    )
    cache_dir: str | None = Field(default=None, description=_NOT_APPLIED)
    staging_behavior: Literal["full", "progressive"] = Field(
        default="full", description=_NOT_APPLIED
    )
    cleanup_trigger: Literal["session_end", "epoch_end", "never"] = Field(
        default="session_end", description=_NOT_APPLIED
    )

    @field_validator("strategy")
    @classmethod
    def _disk_is_not_implemented(cls, value: str) -> str:
        if value == "disk":
            raise ValueError("data.caching.strategy: disk is not implemented; use ram or none")
        return value

    @model_validator(mode="after")
    def _budget_needs_ram(self) -> Self:
        if "ram_budget_mb" in self.model_fields_set and self.strategy != "ram":
            raise ValueError(
                f"data.caching.ram_budget_mb is read only under strategy: ram "
                f"(strategy is {self.strategy!r})"
            )
        return self


class DatasetSourceSchema(DeadKeySchema):
    """Definition of dataset sources for multi-dataset or SSL workflows."""

    model_config = ConfigDict(protected_namespaces=(), extra="ignore", frozen=True)
    DEAD_KEYS = frozenset(
        {
            "data_root",
            "shape_spec",
            "type",
        }
    )
    name: str = Field(default="default")
    variant: str = Field(default="2d_slices")
    split: Literal["train", "val", "both"] = Field(default="train")
    weight: float = Field(default=1.0, gt=0)
    path: str | None = Field(default=None)
    extra_params: dict[str, Any] = Field(default_factory=dict)

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("data.datasets"))  # type: ignore[arg-type]
    )

    @field_validator("variant")
    @classmethod
    def validate_variant(cls, value: str) -> str:
        """Accept only the four canonical variant types."""
        value = value.lower()

        # Consolidated variant types (4 core types)
        valid = [
            "2d_slices",  # Extract 2D slices from 3D volumes
            "2d_full",  # Full 2D images (no slicing)
            "3d_patches",  # Random 3D patches from volumes
            "3d_full",  # Full 3D volumes
        ]

        # Unknown variants must raise — never silently pass through (NN#3). The retired
        # short spellings (2d, 3d, slices, ...) are rewritten by the migrator, not folded here.
        if value not in valid:
            raise ValueError(
                f"DatasetSourceSchema.variant {value!r} is not a recognised "
                f"variant. Valid values: {valid}. "
                "Legacy model-architecture strings (attention_unet, fast_kan) "
                "belong in model.model_type, not data.datasets[].variant. "
                "Retired short spellings are rewritten by "
                "scripts/ci/migrate_dataset_variant_aliases.py."
            )

        return value
