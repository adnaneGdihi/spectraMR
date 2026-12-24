"""``PreprocessedMRIDataset`` on the plane: the owner's constructor over a Rust item core
(``spectramr_io/.../datasets/preprocessed.rs``, family ``preprocessed``).

The index is the owner's: the shell builds the owner (artifact discovery, manifest filters, the
pairing by subject id, the split, ``max_samples`` and the output-domain refusals; no sample is
read there) and keeps its records. Per record the shell resolves once what the owner's builder
resolves per item: the filename ``physics`` vector, ``source_path``, ``subject_id``,
``task_type`` and, under ``load_statistics``, the statistics JSON. Rust reads ``target``,
``input`` and the coil maps as ``PreprocessedSubjectBuilder.build`` does (``kspace_roles`` from
``preprocessed_options``, the derivation ``build_plane_spec`` calls too), GIL released. The
transform runs next, then the output domain, as the owner orders them: ``kspace_2ch`` through the
native channel stacking, ``graph`` through the owner's ``image_to_graph`` (a Python step: the grid
and patch graphs have no Rust kernel yet).

Differences from the owner: an unreadable statistics file raises at construction (the owner drops
it silently, ``except Exception``); a scaled NIfTI held as float64 and a bfloat16 tensor are
refused by name. Equivalence: bitwise, but complex128 coil maps' ``sensitivity`` (1 ulp, libm
``hypot``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from spectramr.config.schemas.enums import GraphRepresentation, OutputDomain
from spectramr.data.encodings import read_nifti
from spectramr.data.index.physics_registry import get_physics_vector
from spectramr.data.index.preprocessed_index import PreprocessedIndex
from spectramr.data.plane._native import native
from spectramr.data.plane.compose import call_fresh
from spectramr.data.plane.datasets._source import dataset_index
from spectramr.data.plane.image import ScalarImage
from spectramr.data.plane.subject import Subject
from spectramr.data.plane_spec.dataset_options import preprocessed_options
from spectramr.data.precision import active_precision
from spectramr.data.preprocessed_graph import image_to_graph
from spectramr.data.staging.plane_sources import PLANE_SOURCES

SOURCE = PLANE_SOURCES["preprocessed"]


def _statistics(path: Path) -> dict:
    try:
        with open(path) as f:
            return json.load(f)
    except Exception as e:
        raise ValueError(
            f"PreprocessedMRIDataset: statistics file {path} cannot be read: {e}"
        ) from e


def _rebuilt(subject: Subject, items: dict) -> Subject:
    """A Subject holding ``items``, keeping ``subject``'s transform history."""
    rebuilt = Subject(items)
    rebuilt.applied_transforms = list(subject.applied_transforms)
    return rebuilt


def _channel_stacked(data: torch.Tensor) -> torch.Tensor:
    """``complex_to_channel_stacked(data, dim=0)``: ``(C, ...)`` complex to ``(2C, ...)`` real."""
    x = data.contiguous()
    out = torch.empty((2 * x.shape[0], *x.shape[1:]), dtype=x.real.dtype)
    native.complex_to_channel_stacked_into(x.numpy(), out.numpy(), dim=0)
    return out


class PreprocessedMRIDataset(torch.utils.data.Dataset):
    """Yields plane Subjects from a preprocessing output directory (``*_image/``)."""

    TASK_ARTIFACT_MAP = PreprocessedIndex.TASK_ARTIFACT_MAP

    def __init__(
        self,
        output_dir: str | Path,
        task_type: str = "reconstruction",
        output_domain: str | OutputDomain = OutputDomain.IMAGE,
        graph_type: str | GraphRepresentation | None = None,
        transform: Callable | None = None,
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
        owner = PreprocessedIndex(
            output_dir,
            task_type=task_type,
            output_domain=output_domain,
            graph_type=graph_type,
            split=split,
            validation_split=validation_split,
            max_samples=max_samples,
            load_coil_sensitivity=load_coil_sensitivity,
            load_statistics=load_statistics,
            contrasts=contrasts,
            sessions=sessions,
            input_artifact=input_artifact,
            target_artifact=target_artifact,
            target_contrasts=target_contrasts,
            target_sessions=target_sessions,
            split_seed=split_seed,
        )
        vars(self).update(vars(owner))
        self.transform = transform
        options = preprocessed_options(
            task_type=self.task_type,
            input_artifact=input_artifact,
            target_artifact=target_artifact,
            precision=active_precision(),
        )
        entries = []
        for s in self._samples:
            links = [("target", str(s.target_path))]
            if s.coil_sensitivity_path is not None:
                links.append(("sensitivity", str(s.coil_sensitivity_path)))
            meta: list[tuple[str, Any]] = []
            if s.statistics_path is not None:
                meta.append(("statistics", _statistics(s.statistics_path)))
            meta += [
                ("physics", get_physics_vector(Path(str(s.input_path)).name).numpy()),
                ("source_path", str(s.input_path)),
                ("subject_id", s.subject_id),
                ("task_type", s.task_type.value),
            ]
            entries.append((str(s.input_path), None, s.subject_id, links, meta))
        self._core = dataset_index(SOURCE, entries, options)

    split_records = PreprocessedIndex.split_records
    available_artifacts = PreprocessedIndex.available_artifacts
    get_statistics = PreprocessedIndex.get_statistics
    _artifact_names = PreprocessedIndex._artifact_names

    @property
    def digest(self) -> str:
        """blake2b-256 of the index and its options: the provenance identity of what is served."""
        return self._core.digest()

    def __len__(self) -> int:
        return len(self._core)

    def __getitem__(self, idx: int) -> Subject:
        if idx < 0:
            idx += len(self)
        subject = self._core.get(idx, ScalarImage, Subject, read_nifti)
        if self.transform is not None:
            subject = call_fresh(self.transform, subject)
        return self._to_output_domain(subject, self._samples[idx])

    def _to_output_domain(self, subject: Subject, sample: Any) -> Subject:
        """The owner's ``_to_output_domain`` over plane images."""
        domain = self.output_domain
        if domain == OutputDomain.IMAGE:
            return subject
        if domain == OutputDomain.GRAPH:
            items = {key: value for key, value in subject.items() if key != "input"}
            items["graph"] = image_to_graph(subject["input"].data, self.graph_type)
            return _rebuilt(subject, items)
        paths = {"input": sample.input_path, "target": sample.target_path}
        items = dict(subject.items())
        for key in self._kspace_keys:
            data = subject[key].data
            if not data.is_complex():
                raise ValueError(
                    f"output_domain={domain.value!r} expects complex k-space in {key!r}, but "
                    f"{paths[key]} loaded as {data.dtype}."
                )
            if domain == OutputDomain.KSPACE_2CH:
                items[key] = ScalarImage(tensor=_channel_stacked(data), affine=subject[key].affine)
        return _rebuilt(subject, items) if domain == OutputDomain.KSPACE_2CH else subject

    def dry_iter(self) -> list[Subject]:
        """Subject shells for the Queue's epoch length, as the owner's (no voxels loaded)."""
        stub = torch.zeros(1, 1, 1, 1)
        return [
            Subject(
                input=ScalarImage(tensor=stub),
                subject_id=s.subject_id,
                task_type=s.task_type.value,
            )
            for s in self._samples
        ]
