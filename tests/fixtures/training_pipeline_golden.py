"""Plumbing for the training-pipeline characterisation golden.

The golden pins what ``run_training_pipeline`` does end to end on a tiny CPU run, so the
``pipelines/train.py`` + ``pipelines/training_loop.py`` split can be shown not to change it. A
spy is attached to a function *object*, not to a module path, so it keeps working while the
function moves between modules and while a name is re-bound under an alias.
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import pkgutil
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tests.fixtures.golden_compare import tensor_digest

FAMILY_ROOTS = ("spectramr.pipelines.training",)
_TIMINGS = {"training_time", "duration_sec", "iterations_per_sec", "train_iterations_per_sec"}
_RUN_ID = re.compile(r"unnamed_run-\d{8}_\d{6}-[0-9a-f]+")
_EXCLUDED_DIRS = {"snapshots", "tensorboard", "report", "report_cases"}


def family_modules() -> list[Any]:
    """Every module that holds the pipeline code, whichever layout dev is in."""
    mods: list[Any] = []
    for root in FAMILY_ROOTS:
        try:
            top = importlib.import_module(root)
        except ModuleNotFoundError as exc:
            if exc.name != root:
                raise
            continue
        mods.append(top)
        if hasattr(top, "__path__"):
            for info in pkgutil.walk_packages(top.__path__, root + "."):
                mods.append(importlib.import_module(info.name))
    return mods


def rng_digest() -> str:
    parts = [
        torch.get_rng_state().numpy().tobytes(),
        repr(random.getstate()).encode(),
        np.random.get_state()[1].tobytes(),
    ]
    return hashlib.sha1(b"".join(parts)).hexdigest()[:10]


class Trace:
    """An ordered event list; ``rng`` events carry the global RNG digest."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.captured: dict[str, Any] = {}

    def mark(self, label: str, *, rng: bool = False) -> None:
        self.events.append(f"{label} rng={rng_digest()}" if rng else label)


def run_length(events: list[str]) -> list[str]:
    """Collapse a repeat of one event (a hook fired every step) into ``event xN``."""
    out: list[str] = []
    for event in events:
        if out and out[-1].split(" x")[0] == event:
            n = int(out[-1].rsplit(" x", 1)[1]) + 1 if " x" in out[-1] else 2
            out[-1] = f"{event} x{n}"
        else:
            out.append(event)
    return out


def _wrap(trace: Trace, original: Any, label: str, rng: bool | str, replace: Any, detail: Any):
    # rng=="exit": the state before the call is whatever the process held, so only the exit counts.
    def spy(*args: Any, **kwargs: Any) -> Any:
        suffix = f"({detail(*args, **kwargs)})" if detail else ""
        trace.mark(f"{label}{suffix}:enter", rng=rng is True)
        out = (replace or original)(*args, **kwargs)
        trace.mark(f"{label}:exit", rng=bool(rng))
        return out

    return spy


def spy_object(
    monkeypatch: Any,
    trace: Trace,
    original: Any,
    label: str,
    *,
    rng: bool | str = True,
    replace: Any = None,
    detail: Any = None,
) -> int:
    """Replace ``original`` wherever the family or its own module binds it; return the count.

    A spy that lands nowhere raises: a stale name must not let a case pass unobserved.
    """
    spy = _wrap(trace, original, label, rng, replace, detail)
    patched = 0
    for mod in [*family_modules(), importlib.import_module(original.__module__)]:
        for name, value in list(vars(mod).items()):
            if value is original:
                monkeypatch.setattr(mod, name, spy)
                patched += 1
    if not patched:
        raise AssertionError(f"spy {label!r} found no binding of {original!r}")
    return patched


def family_function(name: str) -> Any:
    """The function ``name`` defined in the family (it lives in one module at any time)."""
    for mod in family_modules():
        value = vars(mod).get(name)
        if callable(value) and getattr(value, "__module__", None) == mod.__name__:
            return value
    raise AssertionError(f"no family module defines {name!r}")


def spy_class_methods(monkeypatch: Any, trace: Trace, cls: type, label: str, names: list[str]):
    for name in names:
        original = getattr(cls, name)

        def method(self: Any, *a: Any, _o: Any = original, _n: str = name, **k: Any) -> Any:
            trace.mark(f"{label}.{_n}")
            return _o(self, *a, **k)

        monkeypatch.setattr(cls, name, method)


def scrub(value: Any, run_dir: Path) -> Any:
    """Drop timings and machine paths so the same run compares equal anywhere."""
    if isinstance(value, dict):
        return {
            k: scrub(v, run_dir) for k, v in value.items() if k not in _TIMINGS | {"loader_wait", "cpu_profile"}
        }
    if isinstance(value, (list, tuple)):
        return [scrub(v, run_dir) for v in value]
    if isinstance(value, str):
        return _RUN_ID.sub("<RUNID>", value.replace(str(run_dir), "<RUN>"))
    return value


def _rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for row in csv.DictReader(path.open()):
        out.append({k: _cell(v) for k, v in row.items()})
    return out


def _cell(text: str) -> Any:
    try:
        return float(text)
    except (TypeError, ValueError):
        return text


def _checkpoint_digests(run_dir: Path) -> dict[str, Any]:
    from safetensors.torch import load_file

    out = {}
    for path in sorted((run_dir / "checkpoints").rglob("*")):
        if path.suffix == ".safetensors":
            tensors = load_file(str(path))
            out[path.name] = {k: tensor_digest(v) for k, v in sorted(tensors.items())}
    return out


def collect_run_dir(run_dir: Path) -> dict[str, Any]:
    """What a finished run left on disk, comparable across machines."""
    files = sorted(
        _RUN_ID.sub("<RUNID>", str(p.relative_to(run_dir)))
        for p in run_dir.rglob("*")
        if p.is_file()
        and not _EXCLUDED_DIRS & set(p.relative_to(run_dir).parts)
        and p.suffix != ".log"
    )
    final = run_dir / "final_metrics.json"
    summary = next(iter(sorted(run_dir.rglob("run_summary.json"))), None)
    summary_doc = json.loads(summary.read_text()) if summary else {}
    return {
        "files": sorted(set(files)),
        "training_rows": _rows(run_dir / "logs" / "training_metrics.csv"),
        "validation_rows": _rows(run_dir / "logs" / "validation_metrics.csv"),
        "final_metrics": scrub(json.loads(final.read_text()), run_dir) if final.is_file() else None,
        "run_summary_keys": sorted(summary_doc),
        "run_summary": scrub(
            {
                k: summary_doc.get(k)
                for k in (
                    "success",
                    "error",
                    "error_type",
                    "final_loss",
                    "validation_events",
                    "best_weights_restored",
                )
            },
            run_dir,
        ),
        "checkpoints": _checkpoint_digests(run_dir),
    }


def weights_digest(model: Any) -> dict[str, Any]:
    return {k: tensor_digest(v) for k, v in sorted(model.state_dict().items())}
