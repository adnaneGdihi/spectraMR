"""Re-fetch one dataset sample in the main process so its loader stages are traced.

Training samples are built in DataLoader workers, where no trace is active. On a
snapshot step the session fetches ``dataset[index]`` once more here, seeded from the
step, and the traced Compose plus any dataset-level ``record`` calls land in the
step's trace. Every random state the fetch could advance -- torch, NumPy, ``random``,
and the generators the dataset and its transforms hold -- is saved first and
restored after, so the training stream is unchanged whether or not snapshots run.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Iterator
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import numpy as np
import torch

from spectramr.core.snapshot_trace import SnapshotTrace, record
from spectramr.data.stage_common.traced_members import (
    WITHHELD,
    keep_changed,
    plane,
    record_withheld,
)

_MAX_DEPTH = 4
#: A file list of thousands of subjects holds no generator; do not walk all of it.
_MAX_CHILDREN = 64


def _generators(obj: Any, depth: int = 0, seen: set[int] | None = None) -> Iterator[Any]:
    """Every RNG object reachable from ``obj`` through attributes, lists and dicts."""
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > _MAX_DEPTH:
        return
    seen.add(id(obj))
    if isinstance(
        obj, (torch.Generator, np.random.Generator, np.random.RandomState, random.Random)
    ):
        yield obj
        return
    if isinstance(obj, (torch.Tensor, np.ndarray, str, bytes, int, float)):
        return
    if isinstance(obj, dict):
        children = list(obj.values())
    elif isinstance(obj, (list, tuple)):
        children = list(obj)
    else:
        children = list(getattr(obj, "__dict__", {}).values())
    for child in children[:_MAX_CHILDREN]:
        yield from _generators(child, depth + 1, seen)


def _state(g: Any) -> Any:
    if isinstance(g, torch.Generator):
        return g.get_state()
    if isinstance(g, np.random.Generator):
        return g.bit_generator.state
    if isinstance(g, np.random.RandomState):
        return g.get_state()
    return g.getstate()


def _restore(g: Any, state: Any) -> None:
    if isinstance(g, torch.Generator):
        g.set_state(state)
    elif isinstance(g, np.random.Generator):
        g.bit_generator.state = state
    elif isinstance(g, np.random.RandomState):
        g.set_state(state)
    else:
        g.setstate(state)


def source_dataset(dataset: Any) -> Any:
    """The per-subject dataset behind a TorchIO patch ``Queue``; else ``dataset``."""
    return getattr(dataset, "subjects_dataset", dataset)


def _draw_scope(dataset: Any, index: int, seed: int, phase: str) -> AbstractContextManager:
    """A plane dataset draws only inside a ``draw_scope``, which its loader opens per sample;
    the re-fetch opens one seeded from the step. Other datasets need none."""
    if not type(dataset).__module__.startswith("spectramr.data.plane."):
        return nullcontext()
    from spectramr.data.plane import draws

    role = phase if phase in draws.ROLES else None
    return draws.draw_scope(index, seed=seed, role=role)


def _trace_chain(chain: Any, item: Any, index: int) -> None:
    """Run ``item`` through the device chain and record one ``loader`` stage per device stage."""
    from spectramr.data.plane import draws

    root, pass_index, _ = draws.stage_key()
    members = chain.chain.transforms
    hidden = [type(m).__name__ for m in members[: record_withheld(members)]]
    count = itertools.count(len(hidden))

    def held(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        # Copies on the chain's device: the change test compares them later, on the writer thread.
        return {k: v.detach().to(chain.device, copy=True) for k, v in tensors.items()}

    before: list[dict[str, torch.Tensor]] = []

    def output(tensors: dict[str, torch.Tensor]) -> None:
        before.append(tensors)
        record("loader", "dataset_output", {k: plane(v) for k, v in tensors.items()})

    if chain.coil_head is None and not hidden:
        output(held(chain.stage_tensors(item)))

    def on_stage(name: str, batch: Any) -> None:
        if hidden:
            if name == hidden[-1] and name not in hidden[:-1]:
                hidden.clear()
                output(held(chain.stage_tensors(batch, batched=True)))
            elif name in hidden:
                hidden.remove(name)
            return
        now = held(chain.stage_tensors(batch, batched=True))
        if not before:  # the dataset's coil head, which ends its item
            if (taken := chain.coil_head.record) is not None:
                shown = {k: plane(now[key]) for k, key in taken.keys.items() if key in now}
                record("loader", taken.name, shown, params=dict(taken.params))
            output(now)
            return
        shown = {k: plane(v) for k, v in now.items()}
        settle = keep_changed(before[0], now)
        record("loader", f"{next(count):02d}_{name}", shown, settle=settle)
        before[0] = now

    chain.run_item(item, (root, pass_index, [index]), on_stage)


def _drop_withheld(trace: SnapshotTrace, start: int) -> None:
    """Drop what the dataset recorded of its raw image when the chain may not show it."""
    names = [stage.name.partition("#")[0] for stage in trace.stages]
    if WITHHELD in names[start:]:
        del trace.stages[start : names.index(WITHHELD, start)]


def trace_sample(
    trace: SnapshotTrace, dataset: Any, index: int, seed: int, device_chain: Any = None
) -> None:
    """Fetch ``dataset[index]`` under ``trace`` without advancing any training RNG. With the
    loader's ``device_chain`` the item goes through that chain on its device, stage by stage."""
    ds = source_dataset(dataset if device_chain is None else device_chain.view)
    held = [(g, _state(g)) for g in _generators(ds)]
    py_state, np_state = random.getstate(), np.random.get_state()
    batched, recorded = trace.batched, len(trace.stages)
    trace.batched = False
    try:
        with torch.random.fork_rng(devices=[]), _draw_scope(ds, index, seed, trace.phase):
            # Not torch.manual_seed: it also reseeds every GPU generator, which nothing here restores.
            torch.default_generator.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed % 2**32)
            item = ds[index % len(ds)]
            if device_chain is not None:
                _trace_chain(device_chain, item, index)
    finally:
        _drop_withheld(trace, recorded)
        trace.batched = batched
        random.setstate(py_state)
        np.random.set_state(np_state)
        for g, state in held:
            _restore(g, state)


__all__ = ["source_dataset", "trace_sample"]
