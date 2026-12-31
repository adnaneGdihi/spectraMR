"""The validation-twin peek: a probe forward that forks and restores the global RNG."""

from contextlib import contextmanager
from typing import Any

import torch

from spectramr.infrastructure.training.held_out_twin import TwinFeed
from spectramr.pipelines.training.loop.device_feed import open_feed
from spectramr.pipelines.training.validation.staging import (
    _batch_field,
    _flatten_validation_fields,
    _stage_validation_batch,
    _unpack_validation_pair,
    _with_input,
)


def _twin_feed(strategy: Any, staged: Any, target: Any, i: int, call: Any, config: Any) -> TwinFeed:
    """The batch's step with only the loaded input replaced; ``staged`` is the batch as loaded.

    The twin corrupts the input before the validation preprocessing (complex interleave,
    depth flatten, square pad), so the corrupted batch is preprocessed as the ID batch was.
    """

    def step_with_input(corrupted: torch.Tensor) -> Any:
        twin_batch = _with_input(staged, corrupted)
        _flatten_validation_fields(twin_batch, config, strategy)
        twin_input, _ = _unpack_validation_pair(strategy, twin_batch)
        return call(twin_batch, twin_input, target, i)

    return TwinFeed(
        raw_input=_batch_field(staged, "input"), batch_idx=i, step_with_input=step_with_input
    )


@contextmanager
def _isolated_global_rng(device: torch.device):
    """Run a block on the torch, NumPy and ``random`` streams, then restore all three."""
    import random

    import numpy as np

    np_state, py_state = np.random.get_state(), random.getstate()
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            yield
    finally:
        np.random.set_state(np_state)
        random.setstate(py_state)


def peek_validation_twin(pipeline: Any, strategy: Any, config: Any) -> None:
    """Refuse a validation twin the data cannot carry, from one batch, before training starts.

    Every rank peeks its own shard and the ranks decide together (``agree_across_ranks``).
    The peek restores the global RNGs; a dataset that seeds its own state lazily on first
    access is advanced by one batch.
    """
    from spectramr.infrastructure.training.held_out_twin import (
        agree_across_ranks,
        build_validation_twin,
    )
    from spectramr.infrastructure.training.utils.held_out_severity import (
        declared_validation_twin,
    )

    if declared_validation_twin(config) is None:
        return
    from spectramr.domain.exceptions import ConfigurationError

    loader = (getattr(pipeline, "data_loaders", None) or {}).get("val")
    if loader is None:
        raise ConfigurationError(
            "validation.gates.held_out_twin is declared but the run builds no val loader to "
            "score it on."
        )
    from spectramr.data.axis_exposure import resolve_axes_for

    device = torch.device(pipeline.device)
    error: BaseException | None = None
    adapter = None
    with _isolated_global_rng(device):
        feed = open_feed(loader, device, 0)
        try:
            batch = next(feed)
        except StopIteration:
            error = ConfigurationError("this rank's validation shard is empty")
        else:
            staged = _stage_validation_batch(
                batch, strategy, resolve_axes_for(getattr(config, "data", None))
            )
            try:
                adapter = build_validation_twin(
                    strategy,
                    config,
                    device,
                    _batch_field(staged, "input"),
                    _batch_field(staged, "coil_maps"),
                )
            except Exception as exc:  # decided on every rank below, then raised
                error = exc
        finally:
            feed.close()
    agree_across_ranks(error, adapter)
    strategy.validation_twin = adapter
