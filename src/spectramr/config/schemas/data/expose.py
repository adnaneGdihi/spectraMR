"""Data expose and staging blocks."""

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from spectramr.config.schemas.data.loader import _DATA_SUBBLOCK


class DataExposeConfigSchema(BaseModel):
    """Extra per-sample metadata the loader emits alongside the tensors.

    The block name supplies the verb, so the leaves drop their ``expose_``
    prefix: ``expose.scanner_id: true`` reads as the sentence it is. Each flag
    costs a batch key, so a model that never reads one is paying for it.
    """

    model_config = _DATA_SUBBLOCK

    acquisition_params: bool = Field(
        default=False,
        description=(
            "Expose the acquisition-parameter vector "
            "(TR, TE, TI, alpha, B0) on every batch under "
            "batch['acquisition_params']. The vector is published from "
            "data.acquisition_metadata, which must be enabled. Required by "
            "training_mode='score_field_tomography'."
        ),
    )
    # --- SFC / conformal + fMRI/MRF 2026 batch-key exposure flags ---
    # Each flag opts the corresponding key into the batch dict via the
    # per-item key core (`data/plane/datasets/sfc_keys.py`) that
    # `DataPipelineDirector.build_dataloaders` attaches.

    conformal_jacobian: bool = Field(
        default=False,
        description=(
            "Expose batch['conformal_jacobian'] for ConformalDataConsistency "
            "(SFC §2). Default identity Jacobian when the underlying "
            "dataset has no override."
        ),
    )

    cortex_flatten_grid: bool = Field(
        default=False,
        description=(
            "Expose batch['cortex_flatten_grid'] for cortical-conformal "
            "reconstruction (SFC §5, fMRI §3). When a CorticalSurfaceDataset "
            "supplies an override (GIFTI/CIFTI/NumPy) it takes precedence; "
            "otherwise an identity grid is populated."
        ),
    )

    field_strength: bool = Field(
        default=False,
        description=(
            "Expose batch['field_strength'] (main-field B0 in Tesla) for "
            "paired field-strength conditioning (ULF↔HF). Pairs with the "
            "'field_strength' conditioning source. Default: physics.field_strength."
        ),
    )

    field_strength_target: bool = Field(
        default=True,
        description=(
            "Emit batch['field_strength_target'] (Tesla, the per-sample target field) "
            "from the mrixfields paired dataset — read by MRIxFieldsPairedDataset to "
            "gate emission and required by cross-field / field-flow validation. "
            "Pairs with expose_field_strength (source field)."
        ),
    )

    field_strength_pair: bool = Field(
        default=False,
        description=(
            "Stamp batch['field_strength_source_t'] (input-domain B0) and "
            "batch['field_strength_t'] (target-domain B0) on NIfTI ULF pairs from the "
            "records' input_field / target_field. Raises if a record lacks one. Needed "
            "by the B0-conditioned generator; per-record, unlike field_strength_target."
        ),
    )

    glm_design_matrix: bool = Field(
        default=False,
        description=(
            "Expose batch['design_matrix'] for HRF-coupled training "
            "(fMRI §5). Default: simple square-wave stimulus regressor."
        ),
    )

    scanner_id: bool = Field(
        default=False,
        description=(
            "Expose batch['scanner_id'] for cross-vendor harmonisation "
            "(MRF §5). Default: single-scanner id 0 unless the dataset "
            "supplies a per-sample vendor string."
        ),
    )

    site_id: bool = Field(
        default=False,
        description=(
            "Expose batch['site_id'] for multi-site / federated conditioning. "
            "Pairs with the 'site_id' conditioning source and the site Balancer. "
            "Default: single-site id 0 unless the manifest supplies a site key."
        ),
    )


class DataStagingConfigSchema(BaseModel):
    """Where a run reads its input files from: the shared filesystem or a node-local copy.

    A random slice read from the shared filesystem costs 25-90 ms on the clusters
    (cluster run, 2026-10-21); node-local disk does not. Each file is copied once, by ``when``
    either before the first batch or while the run reads.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["off", "node_local"] = Field(
        default="off",
        description=(
            "'off' (default) reads in place. 'node_local' copies every k-space file the "
            "train, validation and test indices name under `root`, and reads the copies."
        ),
    )
    when: Literal["before", "during"] = Field(
        default="before",
        description=(
            "Read only with mode 'node_local': when the copies are made. 'before' (default) "
            "finishes them before the first batch. 'during' starts reading from the shared "
            "filesystem at once, copies the files in the loader's order on at most 2 threads, "
            "and reads each one from its copy as soon as that is complete; a file that cannot "
            "be copied stays on the shared filesystem with one warning. Under 'during', "
            "min_free_gb also applies to the job's memory limit when `root` is a tmpfs. Inputs "
            "copied as whole directories (coil maps, BART pairs, image folders) are still "
            "copied before the first batch."
        ),
    )
    root: str = Field(
        default="/tmp",
        description=(
            "Read only with mode 'node_local': an absolute directory. The copies go under "
            "`<root>/<user>/spectramr_stage`, a 0700 directory per user. Not $TMPDIR, which "
            "is a per-job scratch path on some clusters."
        ),
    )
    min_free_gb: float = Field(
        default=20.0,
        ge=0.0,
        description=(
            "Read only with mode 'node_local': free space that must remain on `root` "
            "after the copy."
        ),
    )
    when_full: Literal["evict", "raise", "read_in_place"] = Field(
        default="evict",
        description=(
            "Read only with mode 'node_local': what a copy that does not fit does. 'evict' "
            "(default) removes this user's least-recently-used staged entries that no live "
            "job holds and that are older than evict_min_age_hours; 'raise' stops the run; "
            "'read_in_place' warns and reads the shared filesystem, the slow path this block "
            "exists to avoid."
        ),
    )
    when_full_after_evict: Literal["raise", "read_in_place"] = Field(
        default="read_in_place",
        description=(
            "Read only with when_full 'evict': what happens when eviction cannot free enough "
            "space. 'read_in_place' (default) warns loudly and reads the shared filesystem; "
            "'raise' stops the run."
        ),
    )
    evict_min_age_hours: float = Field(
        default=6.0,
        ge=0.0,
        description=(
            "Read only with when_full 'evict': an entry used (leased) more recently than "
            "this many hours is never evicted."
        ),
    )
    barrier_timeout_s: float = Field(
        default=7200.0,
        gt=0.0,
        description=(
            "Read only with mode 'node_local' under torch.distributed: timeout of the gloo "
            "group the ranks meet on after the data build, so copy time never counts "
            "against the NCCL step timeout."
        ),
    )
    threads: int = Field(
        default=8,
        ge=1,
        le=32,
        description="Read only with mode 'node_local': parallel file copies (I/O bound).",
    )
    max_tree_gb: float = Field(
        default=200.0,
        gt=0.0,
        description=(
            "Read only with mode 'node_local': the most bytes one staged tree may copy "
            "(a whole directory root, or the files one side-by-side set needs). A tree over "
            "the cap raises before any copy, rather than filling the node-local disk."
        ),
    )

    @field_validator("root")
    @classmethod
    def _root_is_absolute(cls, value: str) -> str:
        if not os.path.isabs(value):
            raise ValueError(f"data.staging.root must be an absolute path, got {value!r}")
        return value
