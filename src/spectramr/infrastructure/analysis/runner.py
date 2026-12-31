"""Run a planned analysis and write its outputs and ``provenance.json``."""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from spectramr import __version__
from spectramr.config.schemas.analysis import AnalysisInput
from spectramr.core import compute_device
from spectramr.core.native_extension import extension_version, spectramr_io
from spectramr.data.analysis import Image, get_kind
from spectramr.data.analysis.files import write_json
from spectramr.data.index.path_resolver import PathResolver
from spectramr.infrastructure.analysis.background import Hashes, Writes, each
from spectramr.infrastructure.analysis.plan import AnalysisConfigError, Plan, PlannedStep, load_plan
from spectramr.infrastructure.analysis.preflight import check_grids, preflight
from spectramr.infrastructure.checkpointing.migration.commit import sha256_of

logger = logging.getLogger(__name__)

__all__ = ["NOTICE", "check_analysis", "run_analysis"]

NOTICE = "Research calculations, not a clinical tool."
PROVENANCE = "provenance.json"

Files = Mapping[str, tuple[AnalysisInput, tuple[Path, ...]]]


class _Values:
    """The live values: an input is read when a step first needs it, all are let go when read last."""

    def __init__(self, files: Files, device: str) -> None:
        self._files, self._device = files, device
        self._live: dict[str, tuple[Any, ...]] = {}

    def get(self, ref: str) -> tuple[Any, ...]:
        if ref not in self._live:
            spec, paths = self._files[ref]
            read = get_kind(spec.kind).read
            self._live[ref] = tuple(each(lambda p: read(spec, p, self._device), paths))  # type: ignore[misc]  # ty: ignore[not-callable]
        return self._live[ref]

    def put(self, ref: str, value: Any) -> None:
        self._live[ref] = (value,)

    def free(self, refs: tuple[str, ...]) -> None:
        for ref in refs:
            self._live.pop(ref, None)


def _arguments(step: PlannedStep, values: _Values) -> dict[str, Any]:
    given = {
        port: [v for ref in refs for v in values.get(ref)] for port, refs in step.reads.items()
    }
    check_grids(step, {p: [v for v in vs if isinstance(v, Image)] for p, vs in given.items()})
    ports = step.entry.ports
    return {port: given[port] if ports[port].many else given[port][0] for port in given}


def _write(
    step: PlannedStep, outputs: Mapping[str, Any], root: Path, writes: Writes
) -> dict[str, str]:
    written = {}
    for name, value in outputs.items():
        kind = get_kind(step.writes[name])
        path = root / step.key / f"{name}{kind.suffixes[0]}"
        writes.put(step.key, kind, path, value)
        written[name] = str(path.relative_to(root))
    return written


def _timed(kind: str, value: Any) -> Any:
    """``value`` without a repetition time where the last axis of its kind is none."""
    return value.untimed() if isinstance(value, Image) and not get_kind(kind).timed else value


def _run_step(step: PlannedStep, values: _Values, root: Path, writes: Writes) -> dict[str, Any]:
    start = time.perf_counter()
    logger.info("[analyse] %s (%s)", step.key, step.entry.name)
    with torch.no_grad():
        outputs = step.entry.run(step.options, **_arguments(step, values))
    if set(outputs) != set(step.writes):
        raise RuntimeError(
            f"step {step.key!r} declares {sorted(step.writes)} but returned {sorted(outputs)}"
        )
    outputs = {name: _timed(step.writes[name], value) for name, value in outputs.items()}
    for name, value in outputs.items():
        values.put(f"{step.key}.{name}", value)
    files = _write(step, outputs, root, writes) if step.write else {}
    values.free(step.frees)
    return {
        "id": step.key,
        "name": step.entry.name,
        "library": [f"spectramr_io.{used}" for used in step.entry.uses],
        "options": step.options.model_dump(mode="json"),
        "reads": {k: list(v) for k, v in step.reads.items()},
        "outputs": files,
        "seconds": round(time.perf_counter() - start, 3),
    }


def _input_record(files: Files, hashes: Hashes) -> dict[str, Any]:
    def hashed(spec: AnalysisInput, paths: tuple[Path, ...]) -> list[dict[str, Any]]:
        return [hashes.record(p) for p in (*paths, *([Path(spec.bvec)] if spec.bvec else []))]

    return {
        name: {"kind": spec.kind, "tr_s": spec.tr_s, "files": hashed(spec, paths)}
        for name, (spec, paths) in files.items()
    }


def _output_root(plan: Plan, output: Path | None, overwrite: bool) -> Path:
    root = Path(PathResolver.resolve(str(output or plan.config.output), must_exist=False))
    if root.exists() and not root.is_dir():
        raise AnalysisConfigError(f"output {root} is a file")
    if root.is_dir() and any(root.iterdir()) and not overwrite:
        raise AnalysisConfigError(
            f"output {root} is not empty; pass --overwrite or another --output"
        )
    root.mkdir(parents=True, exist_ok=True)
    return root


def check_analysis(config_path: Path) -> Plan:
    """Everything ``run_analysis`` would refuse before its first step, without running one."""
    plan = load_plan(config_path)
    preflight(plan)
    return plan


def run_analysis(
    config_path: Path,
    *,
    device: str | None = None,
    output: Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Run the analysis at ``config_path``; returns the path of its ``provenance.json``.

    The record is written at the start as ``incomplete`` and again at the end, a failure included.
    """
    plan = load_plan(config_path)
    files = preflight(plan)
    asked = device or plan.config.device
    source = "cli" if device else "config.device" if plan.config.device else "default"
    decision = compute_device.resolve_torch_device(asked, pipeline="analyse", source=source)
    root = _output_root(plan, output, overwrite)
    hashes = Hashes()
    record: dict[str, Any] = {
        "status": "incomplete",
        "notice": NOTICE,
        "config": {
            "path": str(config_path),
            "sha256": sha256_of(Path(config_path)),
            "analysis": plan.config.model_dump(mode="json"),
        },
        "device": decision.to_dict(),
        "spectramr": __version__,
        "spectramr_io": {
            "version": extension_version(),
            "file": getattr(spectramr_io, "__file__", None),
        },
        "torch": torch.__version__,
        "inputs": _input_record(files, hashes),
        "steps": [],
    }
    target = root / PROVENANCE
    write_json(target, record)
    values, writes = _Values(files, decision.device), Writes()
    current = None
    try:
        with writes:
            for step in plan.steps:
                current = step.key
                record["steps"].append(_run_step(step, values, root, writes))
        hashes.fill()
        record["status"] = "complete"
    except BaseException as exc:
        with contextlib.suppress(OSError):
            hashes.fill()
        record |= {
            "status": "failed",
            "failed_step": writes.failed or current,
            "error": f"{type(exc).__name__}: {exc}",
        }
        raise
    finally:
        write_json(target, record)
    return target
