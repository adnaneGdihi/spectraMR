"""The files of an analysis that are not images: tables, JSON, gradient tables, transforms, Pulseq
sequences, streamlines and RF pulses. Readers take ``(spec, path, device)``, writers
``(path, value)``."""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.config.schemas.analysis import AnalysisInput
from spectramr.core.native_extension import extension_submodule
from spectramr.data.analysis.records import Gradients, Pulse, Sequence, Streamlines, Table
from spectramr.data.gradient_files import parse_bval_file, parse_bvec_file
from spectramr.shared.utils.safe_io import atomic_publish, publish_text

_USER = "spectramr analyse"
_MISSING = "n/a"  # BIDS


def _cell(text: str) -> float | str | None:
    if text in (_MISSING, ""):
        return None
    try:
        return float(text)
    except ValueError:
        return text


def load_table(path: Path) -> Table:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.reader(handle, delimiter="\t") if row]
    if not rows or len(set(rows[0])) != len(rows[0]):
        raise ValueError(f"{path}: needs a header line of distinct column names")
    if ragged := [i + 1 for i, row in enumerate(rows) if len(row) != len(rows[0])]:
        raise ValueError(
            f"{path}: lines {ragged[:5]} do not have {len(rows[0])} tab-separated cells"
        )
    columns = zip(*rows[1:], strict=True) if len(rows) > 1 else ([] for _ in rows[0])
    return Table({n: tuple(map(_cell, c)) for n, c in zip(rows[0], columns, strict=True)})


def read_table(spec: AnalysisInput, path: Path, device: Any) -> Table:
    return load_table(path)


def _text(cell: Any) -> str:
    if cell is None or (isinstance(cell, float) and not math.isfinite(cell)):
        return _MISSING
    return f"{cell:.10g}" if isinstance(cell, float) else str(cell)


def write_table(path: Path, table: Table) -> None:
    lines = ["\t".join(table.columns)]
    lines += ["\t".join(map(_text, row)) for row in zip(*table.columns.values(), strict=True)]
    publish_text(path, "\n".join(lines) + "\n")


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: must hold one JSON object")
    return value


def read_json(spec: AnalysisInput, path: Path, device: Any) -> dict[str, Any]:
    return load_json(path)


def plain(value: Any) -> Any:
    """``value`` as JSON holds it: arrays as lists, a number that is not finite as null."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray | np.generic):
        value = value.tolist()
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    publish_text(path, json.dumps(plain(value), indent=2, allow_nan=False) + "\n")


def read_response(spec: AnalysisInput, path: Path, device: Any) -> Any:
    value = load_json(path)
    if set(value) != {"coefficients"}:
        raise ValueError(f"{path}: a response holds 'coefficients' alone, got {sorted(value)}")
    return torch.as_tensor(value["coefficients"], dtype=torch.float64, device=device)


def write_response(path: Path, value: Any) -> None:
    write_json(path, {"coefficients": value})


def read_gradients(spec: AnalysisInput, path: Path, device: Any) -> Gradients:
    bvals = np.asarray(parse_bval_file(path), dtype=np.float64)
    bvecs = np.asarray(parse_bvec_file(Path(str(spec.bvec))), dtype=np.float64)
    if len(bvals) != len(bvecs):
        raise ValueError(f"{path}: {len(bvals)} b-values but {len(bvecs)} directions")
    return Gradients(bvals, bvecs)


def write_gradients(path: Path, value: Gradients) -> None:
    publish_text(path, " ".join(f"{b:g}" for b in value.bvals) + "\n")
    lines = (" ".join(f"{v:.8f}" for v in row) for row in value.bvecs.T)
    publish_text(path.with_suffix(".bvec"), "\n".join(lines) + "\n")


def read_transform(spec: AnalysisInput, path: Path, device: Any) -> np.ndarray:
    return extension_submodule(_USER, "spatial", ("load_transform",)).load_transform(path)


def write_transform(path: Path, value: Any) -> None:
    library = extension_submodule(_USER, "spatial", ("save_transform",))
    atomic_publish(path, lambda temp: library.save_transform(temp, value))


def read_sequence(spec: AnalysisInput, path: Path, device: Any) -> Sequence:
    library = extension_submodule(_USER, "pulseq", ("read_pulseq",))
    return Sequence(library.read_pulseq(path), device)


def write_streamlines(path: Path, value: Streamlines) -> None:
    library = extension_submodule(_USER, "diffusion", ("write_tck",))
    atomic_publish(
        path, lambda temp: library.write_tck(temp, value.points, value.lengths, value.grid)
    )


def write_pulse(path: Path, value: Pulse) -> None:
    from spectramr.data.plane.writers.service import WRITER

    path.parent.mkdir(parents=True, exist_ok=True)
    WRITER.write_arrays(path, {"rf_hz": value.rf_hz, "dt_s": np.asarray(value.dt_s, np.float64)})
