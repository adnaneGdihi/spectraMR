"""One owner of the held-out passes at the shared validation seam.

``pipelines/train.py::_run_validation`` scores each validation batch once in distribution
and then, through :class:`HeldOutPass`, once per declared level. A SEVERITY level holds the
strategy's own operator (``held_out_level``) at that level; a VALIDATION_TWIN level replaces
the loaded input with the validation twin's corruption of it and leaves the target alone.
Every level runs from the RNG state the in-distribution call started from, so a held-out
score differs from its in-distribution score only by the level. Metrics come back re-keyed
as ``val_<m>_heldout_x<s>`` (SEVERITY) or ``val_<m>_valtwin_x<s>`` (VALIDATION_TWIN), and
``val_heldout_severities`` or ``val_valtwin_levels`` counts the levels. Summary metrics
(KID, IS, ...) are not updated inside a level.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import torch

from spectramr.config.schemas.enums import HeldOutLevelKind
from spectramr.core.device_backend import backend_for
from spectramr.infrastructure.training.utils.held_out_severity import (
    HELD_OUT_COUNT_KEY,
    VALTWIN_COUNT_KEY,
    declared_held_out_levels,
    declared_validation_twin,
    held_out_metric_key,
    valtwin_metric_key,
)
from spectramr.infrastructure.training.utils.support_metrics import FIT_COUNTS
from spectramr.models.interfaces.bottleneck import held_out_scoring

if TYPE_CHECKING:
    from spectramr.infrastructure.training.held_out_twin import TwinFeed

__all__ = [
    "NON_METRIC_KEYS",
    "NO_PASS_COUNTS",
    "HeldOutIdentityError",
    "HeldOutPass",
    "describes_the_pass",
    "held_out_active",
]

logger = logging.getLogger(__name__)

_ACTIVE: ContextVar[bool] = ContextVar("held_out_active", default=False)

#: Report and test-pass sinks the validation loop feeds; a held-out call must not add to them.
_SIDE_CHANNELS = (
    "_per_case_metric_sink",
    "_report_case_recorder",
    "snapshot_session",
    "_test_slice_writer",
    "_test_kspace_exporter",
    "_test_variance_writer",
    "_test_session_writer",
)
#: The in-distribution visuals the image capture reads after the step.
_VISUALS = ("_last_visual_pred", "_last_visual_target")
#: Readouts derived from other passes; re-keying them would nest one readout in another.
_DERIVED_PREFIXES = ("val_ood_", "val_heldout_", "val_valtwin_")
#: Counts and flags strategies write beside their metrics; neither re-keyed nor read as a metric.
NON_METRIC_KEYS = frozenset(
    {
        HELD_OUT_COUNT_KEY,
        "val_ood_accelerations",
        VALTWIN_COUNT_KEY,
        "val_field_reference_real",
        *(f"val_{name}" for name in FIT_COUNTS),
    }
)
_ABSENT = object()


def describes_the_pass(key: str) -> bool:
    """A count or flag of the pass, finite whatever the metrics are."""
    return key in NON_METRIC_KEYS or key.startswith("val_solver_")


class HeldOutIdentityError(RuntimeError):
    """The held-out operator left every comparable score of the whole pass bit-identical."""


def held_out_active() -> bool:
    """True while a held-out level is being scored (derived readouts skip their rungs)."""
    return _ACTIVE.get()


def _rekeyed(key: str, scored: Mapping[str, Any]) -> bool:
    """Whether ``key`` is a metric to re-key; losses, counts and derived readouts are not."""
    if key in NON_METRIC_KEYS or key.startswith(_DERIVED_PREFIXES):
        return False
    if "_heldout_x" in key or "_valtwin_x" in key:
        return False
    if key.startswith("val_"):
        return True
    # Strategies return configured metrics under bare names beside their loss terms; a bare
    # name that also comes as ``val_<name>`` (a computer ``psnr`` beside the strategy's own
    # ``val_psnr``) yields the column to it, so each held-out column pairs with its ID column.
    if f"val_{key}" in scored:
        return False
    return not (key == "loss" or key.startswith("loss_") or key.endswith("_loss"))


def _serves_held_out(strategy: Any) -> bool:
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    operator = getattr(type(strategy), "held_out_level", None)
    return operator is not None and operator is not BaseTrainingStrategy.held_out_level


@contextmanager
def _detached(strategy: Any) -> Iterator[None]:
    """Unhook the report sinks; keep the visuals and ``held_out_restores``; restore all three."""
    kept = _VISUALS + tuple(getattr(type(strategy), "held_out_restores", ()))
    saved = {name: getattr(strategy, name, _ABSENT) for name in _SIDE_CHANNELS + kept}
    for name, value in saved.items():
        if name in _SIDE_CHANNELS and value is not _ABSENT and value is not None:
            setattr(strategy, name, None)
        elif isinstance(value, list):  # extended in place (cascade rows): a level fills a copy
            setattr(strategy, name, list(value))
    token = _ACTIVE.set(True)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
        for name, value in saved.items():
            if value is _ABSENT:
                if name in kept and hasattr(strategy, name):
                    delattr(strategy, name)
            else:
                setattr(strategy, name, value)


class HeldOutPass:
    """Score one batch at every declared held-out level of ``strategy``.

    Build it once per validation pass with :meth:`for_strategy`; ``None`` means the
    strategy declares no level it serves, and the seam adds nothing.
    """

    def __init__(
        self,
        strategy: Any,
        device: torch.device,
        levels: tuple[float, ...],
        kind: HeldOutLevelKind = HeldOutLevelKind.SEVERITY,
        twin: Any = None,
    ) -> None:
        self.strategy = strategy
        self.device = torch.device(device)
        self.levels = levels
        self.kind = kind
        self.twin = twin
        self._changed = 0
        self._unchanged = 0

    @classmethod
    def for_strategy(cls, strategy: Any, device: torch.device) -> HeldOutPass | None:
        held = declared_validation_twin(getattr(strategy, "config", None))
        if held is not None:
            twin = getattr(strategy, "validation_twin", None)
            if twin is None:
                raise RuntimeError(
                    f"{type(strategy).__name__}: validation.gates.held_out_twin is declared "
                    "but no validation twin is attached; the startup peek "
                    "(attach_validation_twin) did not run on this path."
                )
            kind = HeldOutLevelKind.VALIDATION_TWIN
            return cls(strategy, device, tuple(held.levels), kind, twin)
        if not _serves_held_out(strategy):
            return None
        declared = declared_held_out_levels(type(strategy), strategy.config)
        _key, levels = declared.get(HeldOutLevelKind.SEVERITY, ("", ()))
        return cls(strategy, device, tuple(levels)) if levels else None

    def needs_feed(self) -> bool:
        """Whether :meth:`run` needs the batch's :class:`TwinFeed`."""
        return self.kind is HeldOutLevelKind.VALIDATION_TWIN

    def _score_level(
        self, level: float, step: Callable[[], Mapping[str, Any]], feed: TwinFeed | None
    ) -> Mapping[str, Any]:
        if self.kind is HeldOutLevelKind.VALIDATION_TWIN:
            if feed is None:
                raise RuntimeError("a validation-twin level needs the batch's TwinFeed")
            corrupted = self.twin.corrupt(feed.raw_input, level, batch_idx=feed.batch_idx)
            # A strategy with its own held-out scope (e.g. an in-distribution bank) enters it.
            scope = (
                self.strategy.held_out_level(self.kind, level)
                if _serves_held_out(self.strategy)
                else nullcontext()
            )
            with scope:
                return feed.step_with_input(corrupted)
        with self.strategy.held_out_level(HeldOutLevelKind.SEVERITY, level):
            return step()

    def rng_state(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The global CPU and device RNG state; taken just before the in-distribution call."""
        backend = backend_for(self.device)
        cuda = None
        if backend.is_accelerator:
            cuda = backend.get_rng_state_all()[self._rng_index(backend)]
        return torch.get_rng_state(), cuda

    def _rng_index(self, backend: Any) -> int:
        return backend.current_index() if self.device.index is None else self.device.index

    def _restore(self, state: tuple[torch.Tensor, torch.Tensor | None]) -> None:
        torch.set_rng_state(state[0])
        if state[1] is not None:
            backend = backend_for(self.device)
            backend.set_rng_state(state[1], self._rng_index(backend))

    def run(
        self,
        step: Callable[[], Mapping[str, Any]],
        id_metrics: Mapping[str, Any],
        id_rng: tuple[torch.Tensor, torch.Tensor | None],
        feed: TwinFeed | None = None,
    ) -> dict[str, Any]:
        """Re-run ``step`` once per level from the in-distribution call's RNG state.

        Each level replays the in-distribution call's draws (pairing) and the stream resumes
        where it was on entry, so a grid changes neither the ID scores nor the training RNG.
        """
        out: dict[str, Any] = {}
        sources: dict[str, str] = {}
        twin = self.kind is HeldOutLevelKind.VALIDATION_TWIN
        rekey = valtwin_metric_key if twin else held_out_metric_key
        resume = self.rng_state()
        computer = getattr(self.strategy, "validation_metrics_computer", None)
        summaries = (
            computer.suspend_summary() if hasattr(computer, "suspend_summary") else nullcontext()
        )
        try:
            with _detached(self.strategy), summaries:
                for level in self.levels:
                    self._restore(id_rng)
                    with held_out_scoring():
                        scored = self._score_level(level, step, feed)
                    for key, value in scored.items():
                        if _rekeyed(key, scored):
                            held = rekey(level, key)
                            out[held], sources[held] = value, key
        finally:
            self._restore(resume)
        self._tally(out, sources, id_metrics)
        out[VALTWIN_COUNT_KEY if twin else HELD_OUT_COUNT_KEY] = float(len(self.levels))
        return out

    def _tally(
        self, out: Mapping[str, Any], sources: Mapping[str, str], id_metrics: Mapping[str, Any]
    ) -> None:
        """Count the batch as unchanged when every Python-float held-out score equals its ID score."""
        pairs = []
        for held, source in sources.items():
            value, held_value = id_metrics.get(source), out[held]
            if isinstance(value, float) and isinstance(held_value, float):
                # A NaN that stays NaN is unchanged too (a metric not applicable at this size).
                pairs.append(held_value == value or (math.isnan(held_value) and math.isnan(value)))
        if pairs:
            if all(pairs):
                self._unchanged += 1
            else:
                self._changed += 1

    def counts(self) -> dict[str, float]:
        """This rank's per-batch tally, summed across ranks with the batch counts."""
        return {CHANGED_KEY: float(self._changed), UNCHANGED_KEY: float(self._unchanged)}

    def refuse_inert(self, global_counts: Mapping[str, float]) -> None:
        """Raise when, on every rank, the operator changed no batch it could be compared on."""
        changed, unchanged = global_counts[CHANGED_KEY], global_counts[UNCHANGED_KEY]
        if changed == 0 and unchanged > 0:
            raise HeldOutIdentityError(
                f"{type(self.strategy).__name__}: the held-out {self.kind} operator at levels "
                f"{list(self.levels)} left every score of all {round(unchanged)} comparable "
                "validation batch(es) bit-identical to the in-distribution scores: the "
                "operator changes nothing the step reads."
            )
        if changed == 0:
            logger.warning(
                "[held-out] %s returned no Python-float metric to compare, so the check that "
                "its held-out operator changes the scores could not run.",
                type(self.strategy).__name__,
            )


#: Batch-count keys the seam folds into its cross-rank reduction (present at 0 without a pass).
CHANGED_KEY = "heldout_changed"
UNCHANGED_KEY = "heldout_unchanged"
NO_PASS_COUNTS = {CHANGED_KEY: 0.0, UNCHANGED_KEY: 0.0}
