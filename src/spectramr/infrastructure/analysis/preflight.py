"""What can be refused from the files of a plan before the chain starts: a missing file, a header
of another kind, images on different grids, options that do not fit a table."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from spectramr.config.schemas.analysis import AnalysisInput
from spectramr.data.analysis import Image, get_kind
from spectramr.data.analysis.images import Header
from spectramr.data.index.path_resolver import PathResolver
from spectramr.data.readers.parallel_headers import map_headers
from spectramr.data.stage_common.reference_grid import same_grid
from spectramr.infrastructure.analysis.plan import AnalysisConfigError, Plan, PlannedStep

__all__ = ["check_grids", "input_files", "preflight"]


Geometry = Header | Image


def _resolved(spec: AnalysisInput) -> tuple[AnalysisInput, tuple[Path, ...]]:
    """``spec`` with its bvec on this machine, and its files."""
    files = tuple(Path(PathResolver.resolve(f)) for f in spec.files)
    bvec = None if spec.bvec is None else PathResolver.resolve(spec.bvec)
    return spec.model_copy(update={"bvec": bvec}), files


def input_files(plan: Plan) -> dict[str, tuple[AnalysisInput, tuple[Path, ...]]]:
    """Every input's files; one that is missing raises."""
    out = {}
    for name, spec in plan.config.inputs.items():
        try:
            out[name] = _resolved(spec)
        except FileNotFoundError as exc:
            raise AnalysisConfigError(f"input {name!r}: {exc}") from None
        kind = get_kind(spec.kind)
        for path in out[name][1]:
            if not path.is_file() or not path.name.endswith(kind.suffixes):
                raise AnalysisConfigError(
                    f"input {name!r}: {path} is not a {' or '.join(kind.suffixes)} file"
                )
    return out


def check_grids(step: PlannedStep, geometry: Mapping[str, Sequence[Geometry]]) -> None:
    """The images of ports with one grid name have one spatial shape and one affine."""
    first: dict[str, tuple[str, Geometry]] = {}
    for port, images in geometry.items():
        for image in images:
            of, other = first.setdefault(step.entry.ports[port].grid, (port, image))
            here, there = tuple(image.shape[:3]), tuple(other.shape[:3])
            if here != there or not same_grid(there, other.affine, image.affine):
                raise AnalysisConfigError(
                    f"step {step.key!r}: {port!r} {here} is not on the grid of {of!r} {there}, or "
                    "their affines differ; resample one of them first"
                )


def preflight(plan: Plan) -> dict[str, tuple[AnalysisInput, tuple[Path, ...]]]:
    """Check the files of ``plan`` by their headers, and the small ones in full; returns them."""
    files = input_files(plan)
    headers: dict[str, list[Header]] = {}
    light: dict[str, Any] = {}
    for name, (spec, paths) in files.items():
        kind = get_kind(spec.kind)
        try:
            if kind.image is not None:
                found = map_headers(kind.image.check, paths)
                headers[name] = [replace(h, tr_s=spec.tr_s or h.tr_s) for h in found]
            else:
                light[name] = [kind.read(spec, p, "cpu") for p in paths]  # type: ignore[misc]  # ty: ignore[not-callable]
        except ValueError as exc:
            raise AnalysisConfigError(f"input {name!r}: {exc}") from None
    for step in plan.steps:
        geometry = {
            port: [h for ref in refs for h in headers.get(ref, ())]
            for port, refs in step.reads.items()
        }
        check_grids(step, geometry)
        _check_tr(plan, step, headers)
        if step.entry.check is None:
            continue
        read = {**headers, **light}
        given = {port: read[refs[0]][0] for port, refs in step.reads.items() if refs[0] in read}
        counts = {
            port: sum(len(files[ref][1]) if ref in files else 1 for ref in refs)
            for port, refs in step.reads.items()
        }
        try:
            step.entry.check(step.options, given, counts)
        except ValueError as exc:
            raise AnalysisConfigError(f"step {step.key!r}: {exc}") from None
    return files


def _check_tr(plan: Plan, step: PlannedStep, headers: Mapping[str, list[Header]]) -> None:
    if step.entry.needs_tr is None:
        return
    source = plan.sources[step.reads[step.entry.needs_tr][0]]
    if source in headers and headers[source][0].tr_s is None:
        raise AnalysisConfigError(
            f"step {step.key!r} needs the repetition time: the header of {source!r} gives none, or "
            "no unit for it; set tr_s on the input"
        )
