"""Step-0 runtime trace: what a training run built and computed on its first iteration.

Observe-only and always on. The training loop wraps its first completed training
iteration in :meth:`Step0Recorder.observe_train_step`, hands the iteration's
reported keys to :meth:`Step0Recorder.finish_train_step`, and the first in-loop
validation pass to :meth:`Step0Recorder.record_validation`. Rank 0 writes the trace
beside ``resolved_config.json`` after each, so a run that never validates still
leaves a trace saying so; a resumed run writes ``step0_trace.resume_<start>.json``.

Everything recorded is metadata (class names, dtype, shape, ``requires_grad``, the
autograd graph's structure, dict keys); nothing reads a tensor value or syncs. A loss
term is ``pass`` only when ``_stack_components`` saw it, under grad, connected, with
a nonzero weight and a graph reaching the generator's parameters. ``fail`` is kept
for a detached term or a statically zero weight; anything the trace cannot prove is
``unverified``, including every reported key the stack never saw. Names are recorded
as each side spells them: reconciling ``l1`` with ``g_l1`` is the diff tool's job.
No recorder failure reaches training: it is logged once and stamped ``recorder_error``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from spectramr.core.step0_probe import LossTermSink, armed
from spectramr.infrastructure.training.step0_evidence import (
    class_names,
    declared_values,
    describe_output,
    fsdp2_unsharded_owner,
    loss_terms,
    model_classes,
    param_owner,
    qualname,
)

logger = logging.getLogger(__name__)

TRACE_FILENAME = "step0_trace.json"
SCHEMA_VERSION = 2


def trace_path(run_dir: Path, start_iteration: int) -> Path:
    if start_iteration > 0:
        return Path(run_dir) / f"step0_trace.resume_{start_iteration}.json"
    return Path(run_dir) / TRACE_FILENAME


def _layout_block(record: Any) -> dict[str, Any]:
    """The batch-layout record of a phase, or a stamp saying none was built or observed."""
    return record if isinstance(record, dict) else {"status": "not_built"}


class Step0Recorder:
    """Records the first training iteration and the first validation pass, once each."""

    def __init__(self, run_dir: Path | None, *, write: bool, start_iteration: int = 0) -> None:
        self._path = None if run_dir is None else trace_path(Path(run_dir), start_iteration)
        self._write = write
        self.train_done = False
        self.validation_done = False
        self._pending: dict[str, Any] | None = None
        self._logged: set[str] = set()
        self._trace: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "status": "ok",
            "train": None,
            "validation": {"status": "not_run"},
        }

    @property
    def trace(self) -> dict[str, Any]:
        return self._trace

    def _log_once(self, key: str, msg: str, *args: Any, exc_info: bool = False) -> None:
        if key not in self._logged:
            self._logged.add(key)
            logger.error(msg, *args, exc_info=exc_info)

    def _fail(self, phase: str, exc: BaseException | str) -> None:
        detail = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
        self._log_once(
            "error",
            "[step0] recorder failed in %s: %s. Training continues.",
            phase,
            detail,
            exc_info=not isinstance(exc, str),
        )
        self._trace["status"] = "recorder_error"
        self._trace.setdefault("errors", []).append(f"{phase}: {detail}")

    @contextmanager
    def observe_train_step(
        self, *, strategy: Any, pipeline: Any, config: Any, iteration: int, start_iteration: int
    ) -> Iterator[None]:
        """Arm the loss probe and a one-shot output hook for one training iteration."""
        sink, outputs, handle, models = LossTermSink(), [], None, {}
        try:
            raw = getattr(pipeline, "models", None)
            models = (
                {k: v for k, v in raw.items() if v is not None} if isinstance(raw, Mapping) else {}
            )
            sink.param_owner = param_owner(models)
            sink.late_owner = lambda: fsdp2_unsharded_owner(models)
            register = getattr(models.get("generator"), "register_forward_hook", None)
            if callable(register):
                # The as-called module: hooking ``_orig_mod`` would recompile a compiled model.
                handle = register(lambda _m, _a, out: self._on_output(out, outputs, handle))
        except Exception as exc:
            self._fail("arm", exc)
        try:
            with armed(sink):
                yield
        finally:
            if handle is not None:
                handle.remove()
        try:
            self._pending = self._collect(
                strategy, pipeline, config, iteration, start_iteration, models, outputs, handle
            )
            self._pending["_sink"] = sink
        except Exception as exc:
            self._fail("collect", exc)
            self._pending = {"status": "recorder_error", "_sink": sink}

    def _on_output(self, output: Any, outputs: list[dict[str, Any]], handle: Any) -> None:
        try:
            if not outputs:
                outputs.append(describe_output(output, grad_enabled=torch.is_grad_enabled()))
        except Exception as exc:
            outputs.append({"status": "recorder_error", "error": f"{type(exc).__name__}: {exc}"})
            self._fail("output_hook", exc)
        finally:
            if handle is not None:
                handle.remove()

    def _collect(
        self,
        strategy: Any,
        pipeline: Any,
        config: Any,
        iteration: int,
        start_iteration: int,
        models: Mapping[str, Any],
        outputs: list[dict[str, Any]],
        handle: Any,
    ) -> dict[str, Any]:
        if handle is None:
            output: dict[str, Any] = {"status": "no_generator_hook"}
        else:
            output = outputs[0] if outputs else {"status": "not_observed"}
        executor = getattr(strategy, "step_executor", None)
        boundary = getattr(executor, "is_step_boundary", None)
        return {
            "iteration": iteration,
            "start_iteration": start_iteration,
            "gradient_accumulation_steps": executor.gradient_accumulation_steps if executor is not None else None,
            "optimizer_step_boundary": boundary(iteration) if callable(boundary) else None,
            "strategy": qualname(strategy),
            "models": model_classes(models),
            "optimizers": class_names(getattr(pipeline, "optimizers", None)),
            "schedulers": class_names(getattr(pipeline, "schedulers", None)),
            "generator_output": output,
            "generator_identifiable": "generator" in set(param_owner(models).values()),
            "declared": declared_values(strategy, config),
        }

    def finish_train_step(self, result: Any, *, batch_layout: Any = None) -> None:
        """Record the iteration's reported keys and write the trace; a no-op until observed."""
        if self._pending is None or self.train_done:
            return
        pending, self._pending = self._pending, None
        self.train_done = True
        try:
            sink: LossTermSink = pending.pop("_sink")
            if sink.error is not None:
                self._fail("loss_probe", sink.error)
            if pending.get("status") != "recorder_error":
                reported = sorted(str(k) for k in result) if isinstance(result, Mapping) else []
                pending["reported_keys"] = reported
                gen = bool(pending["generator_identifiable"])
                pending["loss_terms"] = loss_terms(sink, reported, gen)
                pending["stacked_observations"] = len(sink.observations)
            self._trace["train"] = pending
        except Exception as exc:
            self._fail("finish", exc)
            self._trace["train"] = {"status": "recorder_error"}
        self._trace["train"]["batch_layout"] = _layout_block(batch_layout)
        self._flush()

    def record_validation(self, metrics: Any, *, iteration: int, batch_layout: Any = None) -> None:
        """Record the first validation pass's metric keys, read-only, and rewrite the trace."""
        if self.validation_done:
            return
        self.validation_done = True
        try:
            keys = sorted(str(k) for k in metrics) if isinstance(metrics, Mapping) else []
            self._trace["validation"] = {
                "status": "observed" if keys else "empty",
                "iteration": iteration,
                "metric_keys": keys,
                "batch_layout": _layout_block(batch_layout),
            }
        except Exception as exc:
            self._fail("validation", exc)
        self._flush()

    def _flush(self) -> None:
        if not self._write:
            return
        if self._path is None:
            self._log_once("no_dir", "[step0] no run directory; %s is NOT written.", TRACE_FILENAME)
            return
        try:
            self._path.write_text(json.dumps(self._trace, indent=2, default=str))
        except (OSError, TypeError, ValueError) as exc:
            logger.error(
                "[step0] failed to write %s: %s. Training continues; the trace is missing.",
                self._path,
                exc,
                exc_info=True,
            )
