"""The sample index of a preprocessing output directory (``*_image/``): the options validated, the
artifacts discovered, inputs and targets paired by subject id, the split and ``max_samples``
applied, and the output domain refused when the artifacts on disk cannot serve it. No sample is
read here."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

from spectramr.config.schemas.enums import GraphRepresentation, OutputDomain
from spectramr.data.index.preprocessed_artifacts import (
    ArtifactDiscovery,
    PreprocessedSample,
    discover_artifacts,
    extract_subject_id,
)
from spectramr.data.index.preprocessed_pairing import build_preprocessed_index
from spectramr.data.plane_spec.preprocessed_task import _KSPACE_ARTIFACT, TaskType
from spectramr.data.splits.declared_subjects import RELEASE
from spectramr.data.splits.resolve import identity_column, split_by_strategy
from spectramr.data.splits.split_utils import record_split_key
from spectramr.data.splits.strategy_table import random_strategy

logger = logging.getLogger(__name__)


class PreprocessedIndex:
    """The index half of ``PreprocessedMRIDataset``, shared by the plane shell."""

    # Task to artifact mapping
    TASK_ARTIFACT_MAP: ClassVar[dict[TaskType, tuple[str, str]]] = {
        TaskType.RECONSTRUCTION: ("kspace", "nifti_reconstructed"),
        TaskType.SUPER_RESOLUTION: ("nifti_reconstructed", "nifti_reconstructed"),
        TaskType.FIELD_TRANSLATION: ("registered", "normalized"),
        TaskType.DENOISING: ("nifti_reconstructed", "nifti_reconstructed"),
        TaskType.COIL_COMBINATION: ("kspace", "nifti_reconstructed"),
        TaskType.KSPACE_GENERATION: ("kspace", "kspace"),
        TaskType.MOTION_CORRECTION: ("kspace", "nifti_reconstructed"),
    }

    def __init__(
        self,
        output_dir: str | Path,
        task_type: str | TaskType = TaskType.RECONSTRUCTION,
        output_domain: str | OutputDomain = OutputDomain.IMAGE,
        graph_type: str | GraphRepresentation | None = None,
        split: str | None = None,
        validation_split: float = 0.1,
        max_samples: int | None = None,
        load_coil_sensitivity: bool = True,
        load_statistics: bool = False,
        contrasts: Sequence[str] | None = None,
        sessions: Sequence[str] | None = None,
        input_artifact: str | None = None,
        target_artifact: str | None = None,
        target_contrasts: Sequence[str] | None = None,
        target_sessions: Sequence[str] | None = None,
        split_seed: int | None = None,
    ) -> None:
        """Validate the options, discover the artifacts and build the split's sample index.

        Args:
            output_dir: Path to preprocessing output directory (*_image/)
            task_type: Type of task (reconstruction, super_resolution, etc.)
            output_domain: Output format (see ``OutputDomain``)
            graph_type: Graph construction method if output_domain is GRAPH
            split: Optional split ('train', 'val', None for all)
            validation_split: Fraction for validation if no manifest split
            max_samples: Maximum samples to load (for debugging)
            load_coil_sensitivity: Whether to load coil maps if available
            load_statistics: Whether to load per-file statistics
            contrasts: Filter specific contrasts (e.g. ['T1w', 'FLAIR'])
            sessions: Filter specific sessions (e.g. ['01', '02'])
            input_artifact: Explicitly select input artifact type (e.g. 'nifti_reconstructed')
            target_artifact: Explicitly select target artifact type (e.g. 'nifti_reconstructed')
            target_contrasts: Filter target contrasts. If None, no filter.
            target_sessions: Filter target sessions. If None, no filter.
            split_seed: Partition seed; required whenever ``split`` is set.

        Raises:
            ValueError: If output_dir doesn't exist or task artifacts unavailable
        """
        self.output_dir = Path(output_dir).resolve()

        if not self.output_dir.exists():
            raise ValueError(f"Output directory does not exist: {self.output_dir}")

        # Parse task type
        if isinstance(task_type, str):
            try:
                self.task_type = TaskType(task_type)
            except ValueError as err:
                raise ValueError(
                    f"Unknown task_type: {task_type}. Available: {[t.value for t in TaskType]}"
                ) from err
        else:
            self.task_type = task_type

        # Store artifact overrides
        self.input_artifact_override = input_artifact
        self.target_artifact_override = target_artifact

        # Session filters read the retired .pkl manifests; a file name carries no session.
        if sessions or target_sessions:
            raise ValueError(
                "PreprocessedMRIDataset: sessions / target_sessions were read from the "
                "preprocessing .pkl manifests, which manifest v1 retired; a file name carries no "
                "session. Remove data.pairing.sessions / target_sessions for this route."
            )
        # Filters
        self.contrasts = [c.upper() for c in contrasts] if contrasts else None
        self.sessions = [str(s) for s in sessions] if sessions else None
        self.target_contrasts = [c.upper() for c in target_contrasts] if target_contrasts else None
        self.target_sessions = [str(s) for s in target_sessions] if target_sessions else None

        # Parse output domain
        if isinstance(output_domain, str):
            try:
                self.output_domain = OutputDomain(output_domain)
            except ValueError as err:
                raise ValueError(
                    f"Unknown output_domain: {output_domain}. "
                    f"Available: {[d.value for d in OutputDomain]}"
                ) from err
        else:
            self.output_domain = output_domain

        # Parse graph type (only required if output_domain is GRAPH)
        if graph_type is not None:
            if isinstance(graph_type, str):
                try:
                    self.graph_type = GraphRepresentation(graph_type)
                except ValueError as err:
                    raise ValueError(
                        f"Unknown graph_type: {graph_type}. "
                        f"Available: {[g.value for g in GraphRepresentation]}"
                    ) from err
            else:
                self.graph_type = graph_type
        else:
            self.graph_type = (
                GraphRepresentation.GRID_8 if self.output_domain == OutputDomain.GRAPH else None
            )

        self.split = split
        self.validation_split = validation_split
        self.load_coil_sensitivity = load_coil_sensitivity
        self.load_statistics = load_statistics

        # Discover available artifacts
        self.artifacts = self._discover_artifacts()
        self._check_output_domain()

        # Build sample index
        self._samples = self._build_index()

        # Apply split
        if split is not None:
            self._samples = self._apply_split(self._samples, split, validation_split, split_seed)

        # Apply max_samples
        if max_samples is not None:
            self._samples = self._samples[:max_samples]

        logger.info(
            f"PreprocessedMRIDataset initialized: {len(self._samples)} samples, "
            f"task={self.task_type.value}, split={split}"
        )

    def _artifact_names(self) -> tuple[str | None, str | None]:
        """The input and target artifact: the explicit override, else the task default."""
        default_input, default_target = self.TASK_ARTIFACT_MAP.get(self.task_type, (None, None))
        return (
            self.input_artifact_override or default_input,
            self.target_artifact_override or default_target,
        )

    def _check_output_domain(self) -> None:
        """Refuse, at construction, an output domain the artifacts on disk cannot honour."""
        domain = self.output_domain
        if domain != OutputDomain.GRAPH and self.graph_type is not None:
            raise ValueError(
                f"graph_type={self.graph_type.value!r} is read only with output_domain='graph', "
                f"not {domain.value!r}."
            )
        input_artifact, target_artifact = self._artifact_names()
        if domain == OutputDomain.GRAPH and input_artifact == _KSPACE_ARTIFACT:
            raise ValueError(
                "output_domain='graph' builds the graph from an image input, but the input "
                f"artifact of task '{self.task_type.value}' is k-space. Set input_artifact "
                "to an image artifact (e.g. 'nifti_reconstructed')."
            )
        self._kspace_keys = tuple(
            key
            for key, artifact in (("input", input_artifact), ("target", target_artifact))
            if artifact == _KSPACE_ARTIFACT
        )
        if domain.serves_kspace and not self._kspace_keys:
            raise ValueError(
                f"output_domain={domain.value!r} needs the k-space artifact "
                f"({self.output_dir / _KSPACE_ARTIFACT}/*.pt or *.h5) as input or target, but task "
                f"'{self.task_type.value}' reads input={input_artifact!r}, "
                f"target={target_artifact!r}. Set input_artifact or target_artifact to "
                f"'{_KSPACE_ARTIFACT}', or use output_domain='image'."
            )

    def _discover_artifacts(self) -> ArtifactDiscovery:
        return discover_artifacts(self.output_dir)

    def _build_index(self) -> list[PreprocessedSample]:
        return build_preprocessed_index(self)

    def _extract_subject_id(self, path: Path) -> str:
        return extract_subject_id(path)

    def _apply_split(
        self,
        samples: list[PreprocessedSample],
        split: str,
        validation_split: float,
        split_seed: int | None,
    ) -> list[PreprocessedSample]:
        """The ``split`` side of a seeded, subject-grouped random partition (``spectramr_io``).

        Raises:
            ValueError: unknown ``split``, no ``split_seed``, or a partition the resolver refuses.
        """
        if split not in ("train", "val"):
            raise ValueError(f"Unknown split value: {split!r}. Expected 'train' or 'val'.")
        if split_seed is None:
            raise ValueError(f"split={split!r} partitions the samples: pass split_seed")
        columns = {"subject_id": identity_column(samples, record_split_key)}
        train_samples, val_samples, _, _ = split_by_strategy(
            samples, columns, random_strategy(validation_split), split_seed, naming=RELEASE
        )
        return val_samples if split == "val" else train_samples

    def split_records(self) -> list[dict]:
        """The records this split serves, for the split guard (SPEC-LIFECYCLE-001 I10)."""
        return [
            {"subject_id": s.subject_id, "file_id": s.subject_id, "path": str(s.input_path)}
            for s in self._samples
        ]

    @property
    def available_artifacts(self) -> list[str]:
        """Return list of available artifact types."""
        return self.artifacts.available_artifacts()

    def get_statistics(self) -> dict[str, int]:
        """Return dataset statistics."""
        return {
            "num_samples": len(self._samples),
            "task_type": self.task_type.value,
            "input_artifact": self.TASK_ARTIFACT_MAP[self.task_type][0],
            "target_artifact": self.TASK_ARTIFACT_MAP[self.task_type][1],
            "available_artifacts": self.available_artifacts,
        }
