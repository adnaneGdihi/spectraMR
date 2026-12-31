"""An episode of scanning: a patient of the scanner twin, a menu of scans, a time budget.

Each action plays the chosen scan on the twin, so the menu may hold scans no stored session has.
A repeated row is averaged into its slot (NEX). The observation is the batch a mapping network
reads plus the action mask; no tissue truth is in it. The truth is kept apart, for the reward.
All data is SIMULATED.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from functools import partial
from typing import Any, ClassVar

import torch

from spectramr.data.plane.datasets._scanner_twin_averages import Repeat
from spectramr.data.plane.datasets._scanner_twin_record import spoiled_facts

from .scan_cache import ScanCache
from .scan_episode import Episode, Patient
from .scan_fault_notes import NOTE_WIDTH, FaultNotes
from .scan_menu import ScanMenu
from .scan_redo import can_redo, keep_last, redo
from .scan_scene import make_scene, truth_of
from .scan_settings_observe import observe_rows
from .scan_visits import VisitCourses

__all__ = ["Episode", "Patient", "ScanEnvironment"]

_CLEAN_KEPT = 256  # (patient, preset, protocol) whose noise-free parts stay on the device


class ScanEnvironment:
    ranges: ClassVar[dict[str, Any]] = {}  #: families a policy sets freely; none for menu rows

    def __init__(self, data: Any, agent: Any, plan: Any, device: torch.device) -> None:
        self.menu = ScanMenu(data, agent, plan, device)
        self.device = device
        self.slices: dict[str, float] = {}  #: protocol to a slice thickness (mm) of its own
        self._scans = ScanCache(agent.cache_mb * 2**20)
        self._clean: OrderedDict[tuple, dict] = OrderedDict()  # noise-free parts of a scan
        self._shadings: dict[tuple, Any] = {}
        self._scenes: OrderedDict[tuple, tuple] = OrderedDict()
        self.redo = agent.redo
        self.fault_notes: FaultNotes | None = None
        self.visits = None if agent.visits is None else VisitCourses(agent.visits, self.menu)

    def note_faults(self) -> None:
        """Keep what was wrong with each scan; call before the first scan."""
        self.fault_notes = FaultNotes(self.menu)

    def keep_references(self) -> None:
        """Keep each scan's noise-free k-space; call before the first scan."""
        self._scans.keep_reference = True

    def references(self, episode: Episode) -> torch.Tensor:
        """``[B, M, H, W]``: the noise-free image of each contrast of the observation."""
        out = []
        for patient, preset in zip(episode.patients, episode.presets, strict=True):
            scans = [self._scan(patient, preset, i, 0) for i in range(len(self.menu.names))]
            out.append(torch.cat([s.combine(s.reference) for s in scans]))
        return torch.stack(out)

    @property
    def actions(self) -> int:
        """What is chosen between, ``stop``, each choosable scanner, then ``redo``."""
        return self.scanner_end + int(self.redo)

    @property
    def scanner_end(self) -> int:
        """One past the last action that chooses a scanner."""
        return len(self.choices) + 1 + (len(self.menu.presets) if self.menu.choose else 0)

    recorded = False  #: a measured person, who has no true maps
    visits: VisitCourses | None = None
    redo = False  #: whether the last action discards the last scan and takes it again
    max_scans: int | None = None  #: scans of an episode; None: the time alone limits them
    params = 0  #: continuous settings of one action
    used_params: torch.Tensor  #: [F, D] of free settings: which each family has

    total = actions  #: columns of :meth:`valid`: the policy's actions, then a baseline's own

    @property
    def stop(self) -> int:
        return len(self.choices)

    @property
    def choices(self) -> list[str]:
        """What a scanning action chooses between."""
        return self.menu.names

    def counts(self, episode: Episode) -> list[list[float]]:
        """``[B, choices]``: how often each was scanned, averages counted, in units of 4."""
        names = self.menu.names
        return [
            [t * self.menu.rows[n].nex / 4.0 for t, n in zip(row, names, strict=True)]
            for row in episode.takes
        ]

    @property
    def history_slots(self) -> int:
        """Contrasts an observation can hold."""
        return len(self.menu.names)

    def scans_of(self, episode: Episode) -> list[list[tuple[str, float]]]:
        """Per patient and contrast of the observation, ``(family, seconds spent on it)``."""
        menu = self.menu
        return [
            [
                (menu.rows[n].scan.family, takes[i] * menu.seconds[preset, i])
                for i, n in enumerate(menu.names)
            ]
            for takes, preset in zip(episode.takes, episode.presets, strict=True)
        ]

    def cycle_rows(self, episode: Episode, valid: torch.Tensor) -> tuple:
        """``(rows that fit [B, R], times played, first action)``, for the ``fixed`` baseline."""
        rows = valid[:, : self.stop]
        return rows, torch.tensor(episode.takes, device=rows.device), 0

    def describe(self) -> dict[str, Any]:
        """For provenance: each row's time and relative SAR on each scanner."""
        menu = self.menu
        rows = {name: row.scan for name, row in menu.rows.items()} | self.ranges
        return {
            **spoiled_facts(rows),
            "seconds": {f"{p}/{menu.names[i]}": s for (p, i), s in menu.seconds.items()},
            "relative_sar": {f"{p}/{menu.names[i]}": s for (p, i), s in menu.sar.items()},
        }

    @property
    def longest_episode(self) -> int:
        return int(self.menu.limits.budget_s // self.menu.min_seconds) + 1 + self.menu.choose

    def _fits(self, episode: Episode, b: int, i: int) -> bool:
        """Whether patient ``b`` may still have menu row ``i``."""
        return self.menu.allowed(episode.presets[b], i, episode.used[b], episode.minutes[b])

    def valid(self, episode: Episode) -> torch.Tensor:
        """``[B, actions]`` bool: what each patient may do next."""
        rows = []
        for b in range(len(episode.presets)):
            row = [False] * self.actions
            if episode.done[b]:
                row[self.stop] = True
            elif not episode.chosen[b]:
                row[self.stop + 1 : self.scanner_end] = [True] * len(self.menu.presets)
            else:
                for i in range(len(self.menu.names)):
                    row[i] = self._fits(episode, b, i)
                row[self.stop] = self.menu.limits.allow_stop or not any(row[: self.stop])
                if self.redo:
                    row[-1] = can_redo(self, episode, b)
            rows.append(row)
        return torch.tensor(rows, device=self.device)

    def _scene(self, patient: Patient, preset: str) -> tuple:
        """``(maps, condition)`` of a patient on a scanner; kept."""
        key = (*patient, preset)
        if key not in self._scenes:
            self._scenes[key] = make_scene(self.menu, self.visits, patient, preset)
            while len(self._scenes) > 64:
                self._scenes.popitem(last=False)
        self._scenes.move_to_end(key)
        return self._scenes[key]

    def sliced(self, maps: Any, protocol: str) -> Any:
        """``maps`` with the slice thickness of ``protocol``, which sets noise and gradients."""
        thick = self.slices.get(protocol)
        return maps if thick is None else replace(maps, slice_mm=thick)

    def _scan(self, patient: Patient, preset: str, row: int, repeat: int) -> Any:
        key = (*patient, preset, row, repeat)
        noise = self.menu.seed("noise", key, repeat)
        name, lines = self.menu.names[row], self.menu.lines[preset, row]
        return self._cached(key, patient, preset, name, lines, noise)

    def _cached(
        self, key: tuple, patient: Patient, preset: str, protocol: str, lines: list[int],
        noise: int,
    ) -> Any:  # fmt: skip
        """The kept scan of ``key``, else one simulated: a repeat of its protocol reuses what has
        no noise in it."""
        row = self.menu.config.protocols[protocol]
        kind = (*patient, preset, row.closed_form, row.echo_shift)

        def make() -> Any:
            maps, condition = self._scene(patient, preset)
            maps = self.sliced(maps, protocol)
            clean = (*patient, preset, protocol)
            kept = self._clean.setdefault(clean, {})
            self._clean.move_to_end(clean)
            while len(self._clean) > _CLEAN_KEPT:
                self._clean.popitem(last=False)
            # One repetition of one, seeded as a single scan: a motion is drawn from ``noise``.
            self.menu.ready(protocol, maps.slice_mm, lines)
            played = condition._replace(repeat=Repeat(0, 1, noise, kept))
            scan = self.menu.scanner.acquire(self.menu.anatomy, protocol, maps, played, lines, noise)
            if self.fault_notes is not None:
                self.fault_notes.write(key, protocol, played, maps, scan)
            return scan

        scan = self._scans.get(key, kind, make)
        self._note = None if self.fault_notes is None else self.fault_notes.read(key, make)
        return scan

    def _add(self, episode: Episode, b: int, slot: int, scan: Any) -> None:
        """One repeat, just read from :meth:`_cached`, into its slot."""
        episode.kspace[b, slot] += scan.measured
        episode.averages[b, slot] += 1
        if self._note is not None:
            episode.notes[b, slot] = torch.maximum(episode.notes[b, slot], self._note)
        episode.mask[b, slot] = scan.mask[0]
        episode.coils[b] = scan.coils
        episode.noise[b, slot] = scan.noise_std

    def _first_visit(self, patients: list[Patient]) -> list[Patient]:
        return [p if self.visits is None else (*p[:3], 0) for p in patients]

    @property
    def _note_width(self) -> int:
        return 0 if self.fault_notes is None else NOTE_WIDTH

    def reset(self, patients: list[Patient], presets: list[str | None]) -> Episode:
        """``presets`` names each patient's scanner; None, or a choice of several, leaves it to
        the policy's first action. The localiser is scanned as soon as the scanner is fixed."""
        m = len(self.menu.names)
        fixed = [None if self.menu.choose else (p or self.menu.default_preset) for p in presets]
        episode = Episode.empty(
            self._first_visit(patients), [p or self.menu.default_preset for p in fixed],
            [p is not None for p in fixed], contrasts=m, rows=m, coils=self.menu.config.n_coils,
            n=self.menu.config.matrix, device=self.device, note=self._note_width,
        )  # fmt: skip
        for i, preset in enumerate(fixed):
            if preset is not None:
                self.localise(episode, i)
        return episode

    def localise(self, episode: Episode, b: int) -> None:
        self._take(episode, b, self.menu.localiser)

    def _take(self, episode: Episode, b: int, row: int) -> None:
        patient, preset = episode.patients[b], episode.presets[b]
        nex = self.menu.rows[self.menu.names[row]].nex
        first, seconds = episode.takes[b][row] * nex, self.menu.seconds[preset, row]
        keep_last(self, episode, b, row, seconds, partial(self._take, episode, b, row))
        for k in range(nex):
            self._add(episode, b, row, self._scan(patient, preset, row, first + k))
        episode.takes[b][row] += 1
        episode.used[b] += seconds
        minutes = self.menu.rows[self.menu.names[row]].scan.contrast_minutes
        if minutes is not None:
            episode.minutes[b] = minutes

    def step(self, episode: Episode, actions: list[int], draws: Any = None) -> list[float]:
        """Act once per patient; returns the scan minutes each spent. A masked action raises.
        ``draws`` are the settings of a continuous action; a menu row has none."""
        valid = self.valid(episode).tolist()
        spent = []
        for b, action in enumerate(actions):
            if not valid[b][action]:
                raise ValueError(f"scan_agent: action {action} is masked for patient {b}")
            before = episode.used[b]
            if episode.done[b]:
                pass
            elif action == self.stop:
                episode.done[b] = True
            elif action >= self.scanner_end:
                redo(episode, b)
            elif action > self.stop:
                episode.presets[b] = self.menu.presets[action - self.stop - 1]
                episode.chosen[b] = True
                self.localise(episode, b)
            else:
                self._take(episode, b, action)
            # The localiser is part of the scanner choice, not of a step.
            choice = self.stop < action < self.scanner_end
            spent.append(0.0 if choice else (episode.used[b] - before) / 60.0)
        for b, chosen in enumerate(episode.chosen):
            if chosen and not any(self._fits(episode, b, i) for i in range(len(self.menu.names))):
                episode.done[b] = True
        return spent

    def observe(self, episode: Episode) -> dict[str, Any]:
        """The batch keys of a session, from what was acquired. A patient with no scanner yet has
        nothing."""
        return observe_rows(self, episode)

    def truth(self, episode: Episode, scale: torch.Tensor) -> dict[str, torch.Tensor]:
        """The maps of each patient on the image grid, PD in the episode's ``scale``. Simulation
        only: the reward reads it, the policy never does."""
        return truth_of(self, episode, scale)
