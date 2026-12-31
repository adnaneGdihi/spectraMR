"""Chooses the simulated acquisition conditions of each epoch from the probe scores.

The score of a cell is ``log(NMSE network / NMSE zero-filled input)`` over its probe items (lower
is better). A decision taken in epoch ``e`` holds from ``e + 1``. Every epoch's items are a pure
function of the SeedPlan, the decisions and the epoch, so a resume regenerates them from the
decisions alone and the replay memory needs no separate state.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.config.schemas.condition_controller import ConditionControllerConfigSchema
from spectramr.core.condition_schedule import Cell, ScheduleBook
from spectramr.core.seed_streams import SeedStream
from spectramr.core.seeding import SeedPlan
from spectramr.infrastructure.training.condition_plan import draw_epoch, progress_of
from spectramr.infrastructure.training.condition_scanners import scanner_scores

logger = logging.getLogger(__name__)

SCHEDULE_LOG = "condition_schedule.jsonl"


@dataclass(frozen=True)
class ProbeScores:
    """One validation pass's score per cell, and the split it was measured on."""

    split: str
    y: tuple[float, ...]


class ConditionController:
    """Base of the registered controllers; a subclass only answers ``fresh_shares``."""

    def __init__(
        self,
        config: ConditionControllerConfigSchema,
        *,
        cells: Sequence[Cell],
        train_patients: int,
        epoch_items: int,
        evaluation_digest: str,
        plan: SeedPlan,
        log_path: Path | None = None,
        heldout_cells: Sequence[Cell] = (),
    ) -> None:
        self.config = config
        self.cells = tuple(cells)
        #: What a test pass may score; no decision reads past ``cells``.
        self.reported = (*self.cells, *heldout_cells)
        self.train_patients = int(train_patients)
        self.epoch_items = int(epoch_items)
        self.evaluation_digest = str(evaluation_digest)
        self.log_path = log_path
        self._plan = plan
        anatomies = {cell.anatomy for cell in self.cells}
        staged = {a for stage in config.stages for a in stage.anatomies}
        if unknown := sorted(staged - anatomies):
            raise ValueError(
                f"condition_controller.stages names {unknown}; the data hold {sorted(anatomies)}."
            )
        if self.train_patients < 1 or self.epoch_items < 1 or not self.cells:
            raise ValueError("the scheduled dataset needs cells, patients and items.")
        self.decisions: dict[int, list[float]] = {}
        self.history: list[list[float]] = []
        self.best: list[float | None] = [None] * len(self.cells)
        self._epochs: list[torch.Tensor] = []
        self._seen: dict[int, dict[int, None]] = {}
        self._shares_before: list[float] | None = None
        self._continues_log = log_path is not None and log_path.exists()
        self._logged_epochs = 0
        self.book = ScheduleBook(self.epoch_items, self.plan_epoch)
        self._write(
            {
                "record": "run",
                "simulated": True,
                "config": config.model_dump(mode="json"),
                "cells": [cell.name for cell in self.cells],
                "evaluation_digest": self.evaluation_digest,
            }
        )

    def fresh_shares(self, progress: Sequence[float]) -> np.ndarray:
        """Shares of the fresh items over the introduced cells, given their progress."""
        raise NotImplementedError

    def introduced(self, epoch: int) -> list[int]:
        if not self.config.stages:
            return list(range(len(self.cells)))
        open_ = {a for s in self.config.stages if s.from_epoch <= epoch for a in s.anatomies}
        return [i for i, cell in enumerate(self.cells) if cell.anatomy in open_]

    def plan_epoch(self, epoch: int) -> torch.Tensor:
        while len(self._epochs) <= epoch:
            self._epochs.append(self._draw(len(self._epochs)))
        return self._epochs[epoch]

    def _draw(self, epoch: int) -> torch.Tensor:
        cells = self.introduced(epoch)
        past = [e for e in self.decisions if e <= epoch]
        progress = self.decisions[max(past)] if past else [0.0] * len(self.cells)
        shares = self.fresh_shares([progress[c] for c in cells])
        items, replayed = draw_epoch(
            cells=cells,
            shares=shares,
            seen=self._seen,
            n_items=self.epoch_items,
            retention_share=self.config.retention_share,
            train_patients=self.train_patients,
            rng=self._plan.numpy_generator(SeedStream.SCANNER_TWIN_SCHEDULE, epoch),
        )
        for cell, patient in items.tolist():
            self._seen.setdefault(cell, {})[patient] = None
        self._report_epoch(epoch, cells, shares, items, replayed)
        return torch.from_numpy(items)

    def _report_epoch(
        self, epoch: int, cells: list[int], shares: np.ndarray, items: np.ndarray, replayed: int
    ) -> None:
        counts = np.bincount(items[:, 0], minlength=len(self.cells)).tolist()
        by_cell = {self.cells[i].name: n for i, n in enumerate(counts) if n}
        full = np.zeros(len(self.cells))
        full[cells] = shares
        rounded = np.round(full, 4).tolist()
        changed = self._shares_before is not None and rounded != self._shares_before
        self._shares_before = rounded
        if epoch < self._logged_epochs:  # redrawn on resume; the log already holds it
            return
        classes = sorted({self.cells[i].patient_class for i, n in enumerate(counts) if n})
        logger.info(
            "[condition] epoch %d (SIMULATED)%s: %d items, %d replayed, anatomies %s, "
            "patient classes %s, counts %s",
            epoch,
            " SCHEDULE CHANGED" if changed else "",
            self.epoch_items,
            replayed,
            sorted({c.split("/")[0] for c in classes}),
            classes,
            by_cell,
        )
        self._write(
            {
                "record": "epoch",
                "epoch": epoch,
                "counts": by_cell,
                "replayed_share": replayed / self.epoch_items,
                "shares": rounded,
                "changed": changed,
            }
        )

    def forgetting(self, y: Sequence[float], epoch: int) -> list[float]:
        """Score now minus the best since introduction, at least 0, per introduced cell."""
        return [
            0.0 if (best := self.best[c]) is None else max(0.0, y[c] - best)
            for c in self.introduced(epoch)
        ]

    def decide(self, scores: ProbeScores, epoch: int) -> dict[str, Any]:
        """The decision of a validation pass in ``epoch``; changes nothing until :meth:`apply`."""
        if scores.split != "val":
            raise ValueError(
                f"the condition controller takes probe ('val') scores only, got {scores.split!r}: "
                "a held-out score that steers training is no longer held out."
            )
        if len(scores.y) != len(self.cells) or not np.isfinite(scores.y).all():
            raise ValueError(f"need one finite score per cell, got {scores.y}.")
        history = [*self.history, list(scores.y)]
        return {
            "epoch": epoch + 1,
            "y": list(scores.y),
            "progress": progress_of(history, self.config.window, self.config.min_progress),
        }

    def apply(self, decision: dict[str, Any]) -> None:
        effective, y = decision["epoch"], decision["y"]
        if effective < len(self._epochs):
            raise RuntimeError(f"epoch {effective} is already drawn; the decision came too late.")
        for c in self.introduced(effective - 1):
            self.best[c] = y[c] if (best := self.best[c]) is None else min(best, y[c])
        self.history.append(list(y))
        self.decisions[effective] = list(decision["progress"])
        self._write({"record": "decision", **decision})

    def record_held_out(self, y: Sequence[float | None]) -> None:
        """Log held-out scores, one per ``reported`` cell; never stored in the controller."""
        scored = [(c, v) for c, v in zip(self.reported, y, strict=True) if v is not None]
        by_cell = {cell.name: v for cell, v in scored}
        logger.info("[condition] held-out score per cell (reported only): %s", by_cell)
        record: dict[str, Any] = {"record": "held_out", "y": by_cell}
        if len(self.reported) > len(self.cells):
            record["scanners"] = scanners = scanner_scores(scored, {c.preset for c in self.cells})
            logger.info("[condition] held-out score per scanner (reported only): %s", scanners)
        self._write(record)

    def record_lesions(
        self, split: str, rows: list[dict[str, Any]], adc: list[dict[str, Any]]
    ) -> None:
        """Log the per-scan lesion rows of a pass; they steer nothing."""
        if not rows:
            return
        logger.info(
            "[condition] %s lesion rows (SIMULATED): %d scans of %d patients, mean NMSE inside "
            "the lesion %.4f (zero-filled %.4f), %d lesion ADC pairs",
            split,
            len(rows),
            len({row["subject_id"] for row in rows}),
            sum(row["nmse"] for row in rows) / len(rows),
            sum(row["nmse_input"] for row in rows) / len(rows),
            len(adc),
        )
        self._write({"record": "lesions", "split": split, "rows": rows, "adc": adc})

    def _fingerprint(self) -> dict[str, Any]:
        return {
            "config": self.config.model_dump(mode="json"),
            "cells": [cell.name for cell in self.cells],
            "train_patients": self.train_patients,
            "epoch_items": self.epoch_items,
            "evaluation_digest": self.evaluation_digest,
        }

    def state_dict(self) -> dict[str, Any]:
        return copy.deepcopy(
            {
                **self._fingerprint(),
                "decisions": {str(e): p for e, p in self.decisions.items()},
                "history": self.history,
                "best": self.best,
                "epochs_drawn": len(self._epochs),
            }
        )

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if self._epochs:
            raise RuntimeError("controller state must be restored before the first epoch is drawn.")
        differing = sorted(k for k, v in self._fingerprint().items() if state.get(k) != v)
        if differing:
            raise ValueError(
                f"cannot resume the condition controller: {differing} differ from the checkpoint. "
                "A changed evaluation set or schedule makes the scores incomparable."
            )
        self.decisions = {int(e): list(p) for e, p in state["decisions"].items()}
        self.history = [list(y) for y in state["history"]]
        self.best = list(state["best"])
        self._logged_epochs = state["epochs_drawn"] if self._continues_log else 0

    def _write(self, record: dict[str, Any]) -> None:
        if self.log_path is not None:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
