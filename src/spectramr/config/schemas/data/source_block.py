"""Data source block."""

from typing import Any, Literal

from pydantic import (
    BaseModel,
    Field,
    SerializationInfo,
    ValidatorFunctionWrapHandler,
    field_serializer,
    field_validator,
    model_validator,
)

from spectramr.config.schemas.data.loader import _DATA_SUBBLOCK
from spectramr.shared.utils.path_normalizer import DeclaredPath, PathNormalizer


class DataSourceConfigSchema(BaseModel):
    """WHERE the bytes come from -- roots, indices and manifests.

    Six answers to one question: the tree they live under (``root``), how that tree is arranged
    (``layout``), and the four files that enumerate what to read from it.

    ``dataset_type`` is deliberately NOT here. It is a DISPATCH key rather than
    a location -- ``dataset_instantiator``, ``config_health_checker`` and
    ``axis_exposure.DATASET_TYPE_SIGNAL_DOMAINS`` branch on it, and the plan
    binds it to ``workflow.regime``. 636 arms declare it as the first line of
    their ``data:`` block, where nothing about it is ambiguous, so nesting it
    would cost a corpus-wide fold and buy a reader nothing. ``datasets`` and
    ``manifest_roles`` stay for a different reason: both are already nested
    blocks, and this phase groups scalars rather than re-parenting blocks.

    ``data_root`` and ``data_layout`` drop their ``data_`` prefix -- the
    top-level block supplies it, as with ``expose_scanner_id`` ->
    ``expose.scanner_id``. The ``_path`` leaves keep their full names: under the
    plan's rule ``<thing>_path`` is a file, and ``index``/``validation_index``/
    ``paired_manifest`` are the things.

    ``root`` carries its ``field_validator`` across. Leaving it behind would be
    a hard ``PydanticUserError`` at import -- the one failure mode in this
    decomposition that cannot be missed.
    """

    model_config = _DATA_SUBBLOCK

    root: str = Field(
        default="./data",
        description="Root folder containing the dataset (e.g. 'databases/fastmri/knee_singlecoil')",
    )

    layout: Literal["flat", "bids"] = Field(
        default="flat",
        description="Directory layout: 'flat' (all files in root/split) or 'bids' (sub-*/ses-*/anat/*.nii.gz)",
    )

    index_path: str | None = Field(
        default=None,
        description="Path to pre-computed .pkl index for fast startup (required for H5)",
    )

    validation_index_path: str | None = Field(
        default=None,
        description="Path to pre-computed .pkl index for validation set (overrides default split)",
    )

    test_index_path: str | None = Field(
        default=None,
        description=(
            "Index/manifest of the HELD-OUT test set: the records a paper reports "
            "on, never the ones that select the checkpoint (that is validation). "
            "Must differ from index_path and validation_index_path; the "
            "`held_out_test_split_disjoint` witness checks the records too. "
            "A finished run scores it once on its final weights (`pipelines/test_pass.py`) and "
            "writes `final_eval.json`; it never feeds checkpoint selection. "
            "Declaring it is a protocol change (cohort review 2026-09-02, T0.3): "
            "numbers stop being comparable with runs that reported on validation."
        ),
    )

    calibration_index_path: str | None = Field(
        default=None,
        description=(
            "Index/manifest of the Stage A residual CALIBRATION set: the records "
            "`spectramr infer --calibrate-residual` fits the per-cell kappa table on. Must differ "
            "from index_path, validation_index_path and test_index_path; the "
            "`calibration_split_disjoint` witness checks the subjects too. Stamped in the artifact."
        ),
    )

    test_pass: Literal["train_end", "infer"] = Field(
        default="train_end",
        description=(
            "When `test_index_path` is scored. 'train_end': once, on the finished run's "
            "weights. 'infer': only on request, by `spectramr infer --test-split` (or "
            "`train --validate-only`), so a training run never reads the test set."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def _held_out_test_index_is_distinct(cls, data: Any) -> Any:
        """A test manifest that is also the train or validation manifest is not held out."""
        if isinstance(data, dict):
            test = data.get("test_index_path")
            if test:
                for key in ("index_path", "validation_index_path"):
                    if data.get(key) and str(data[key]) == str(test):
                        raise ValueError(
                            f"data.source.test_index_path equals data.source.{key} "
                            f"({test!r}): a held-out test set cannot be the set the model "
                            "trains on or selects its checkpoint with."
                        )
        return data

    @model_validator(mode="before")
    @classmethod
    def _calibration_index_is_distinct(cls, data: Any) -> Any:
        """A calibration manifest shared with train, validation or test fits kappa on scored data."""
        if isinstance(data, dict):
            calibration = data.get("calibration_index_path")
            if calibration:
                for key in ("index_path", "validation_index_path", "test_index_path"):
                    if data.get(key) and str(data[key]) == str(calibration):
                        raise ValueError(
                            f"data.source.calibration_index_path equals data.source.{key} "
                            f"({calibration!r}): the residual calibration set must be disjoint "
                            "from the sets the model trains, selects and reports on."
                        )
        return data

    paired_manifest_path: str | None = Field(
        default=None,
        description=(
            "Path to a committed v4 paired JSON manifest (its generator script was removed). "
            "When set, bypasses the BIDS directory crawl and uses pre-computed pairs. "
            "Supports PathResolver cluster-relative paths."
        ),
    )

    preprocessing_dir: str | None = Field(
        default=None,
        description="Path to preprocessed dataset directory (for dataset_type='preprocessed')",
    )

    @field_validator("root", mode="wrap")
    @classmethod
    def normalize_root(cls, value: Any, handler: ValidatorFunctionWrapHandler) -> str:
        """Expand and resolve the tree root, keeping its declared form for the plan digest;
        existence is not required here. A root that is already a ``DeclaredPath`` (a python-mode
        ``model_dump`` re-validated) is kept, since ``str`` validation would drop its record."""
        if isinstance(value, DeclaredPath):
            return value
        return PathNormalizer.normalize_declared(handler(value))

    @field_serializer("root")
    def _root_as_read(self, value: str, info: SerializationInfo) -> str:
        """Every dump writes the resolved path that is read, never a path a later cwd could re-resolve.

        A python-mode authored-keys dump (``exclude_unset``: ``apply_overrides``, ablation, pipeline
        stages, each re-validated in the same process) hands back the ``DeclaredPath`` itself, so the
        rebuilt settings keep the declared form the plan digest hashes. Every other dump, JSON
        included, is a plain ``str``.
        """
        if not info.mode_is_json() and info.exclude_unset and isinstance(value, DeclaredPath):
            return value
        return str(value)
