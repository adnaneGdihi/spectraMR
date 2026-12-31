"""An episode in which the policy sets each scan: a family, then its TR, TE and the rest.

Actions are the families, ``stop`` and the choosable scanners; the settings come as fractions of
the box the limits and the library leave (:mod:`.scan_settings`), so every draw can be played.
The menu gives the localiser and the sequence the ``fixed`` baseline repeats; its rows are
further actions that no policy draws. Scans of one setting share a slot and are averaged.
All data is SIMULATED.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from functools import partial
from typing import Any

import torch

from .scan_choices import FamilyOffers
from .scan_design import require_designable
from .scan_environment import Episode, Patient, ScanEnvironment
from .scan_limits import relative_sar, scan_seconds
from .scan_probe import require_played, require_within
from .scan_redo import can_redo, keep_last, redo
from .scan_settings_observe import observe_slots

__all__ = ["KEPT", "SettingsEnvironment"]

#: Dynamic protocols kept written before the oldest is dropped.
KEPT = 256


class SettingsEnvironment(ScanEnvironment):
    def __init__(self, data: Any, agent: Any, plan: Any, device: torch.device) -> None:
        super().__init__(data, agent, plan, device)
        settings, scanner = agent.settings, self.menu.scanner
        self.ranges = settings.families
        self.families = list(self.ranges)
        self.offers = FamilyOffers(self.menu, self.ranges)
        self.params = len(self.offers.names)
        if "fisher_design" in agent.baselines:
            require_designable(self.families)
        self.n_slots, self.max_scans = settings.slots, settings.max_scans
        #: ``[F, D]``: the settings each family has; the policy's others move nothing.
        self.used_params = torch.tensor(
            self.offers.moving(), dtype=torch.float32, device=device
        )
        self._written: list[str] = []  # least recently played first
        self._kept = KEPT
        # A played family fixes the coils of a scene, as a stored session holding one would.
        scanner.fixed_coils = any(
            (f != "spin_echo" or self.offers.coarser(f))
            and self.values(f, self.menu.default_preset, [0.5] * self.params, 1e9) is not None
            for f in self.families
        )
        require_within(self)
        #: Scans of a scanner with errors tried at the ends of the ranges; 0 without errors.
        self.probed = require_played(self)

    @property
    def total(self) -> int:
        return self.actions + len(self.menu.names)

    @property
    def choices(self) -> list[str]:
        return self.families

    @property
    def longest_episode(self) -> int:
        rows = int(self.menu.limits.budget_s // self.menu.min_seconds)  # the fixed baseline's
        localiser = self.menu.rows[self.menu.names[self.menu.localiser]].scan.family
        # max_scans counts families alone: another localiser is taken again until the time is used.
        uncounted = self.redo and localiser not in self.families
        most = self.max_scans or 0
        longest = most + rows if uncounted else max(most, rows)
        return longest + 1 + self.menu.choose

    def values(self, family: str, preset: str, fractions: list[float], left: float) -> dict | None:
        return self.offers.values(family, preset, fractions, left)

    def counts(self, episode: Episode) -> list[list[float]]:
        return [[t / 4.0 for t in row] for row in episode.takes]

    @property
    def history_slots(self) -> int:
        return self.n_slots

    def scans_of(self, episode: Episode) -> list[list[tuple[str, float]]]:
        out = []
        for slots, seconds in zip(episode.slots, episode.slot_seconds, strict=True):
            families = [self.menu.config.protocols[name].family for _, name, _ in slots]
            out.append(list(zip(families, seconds, strict=True)))
        return out

    def cycle_rows(self, episode: Episode, valid: torch.Tensor) -> tuple:
        takes = torch.tensor(episode.row_takes, device=valid.device)
        return valid[:, self.actions :], takes, self.actions

    def describe(self) -> dict[str, Any]:
        return {
            **super().describe(),
            **self.offers.describe(),
            **({"probed": self.probed} if self.probed else {}),
        }

    def reset(self, patients: list[Patient], presets: list[str | None]) -> Episode:
        b, m = len(patients), self.n_slots
        self._kept = max(KEPT, 2 * b * m)  # every slot of a batch stays readable
        fixed = [None if self.menu.choose else (p or self.menu.default_preset) for p in presets]
        episode = Episode.empty(
            self._first_visit(patients), [p or self.menu.default_preset for p in fixed],
            [p is not None for p in fixed], contrasts=m, rows=len(self.families),
            coils=self.menu.config.n_coils, n=self.menu.config.matrix, device=self.device,
            note=self._note_width,
        )  # fmt: skip
        episode.slots = [[] for _ in range(b)]
        episode.slot_seconds = [[] for _ in range(b)]
        episode.row_takes = [[0] * len(self.menu.names) for _ in range(b)]
        episode.thrown = [{} for _ in range(b)]
        for i, preset in enumerate(fixed):
            if preset is not None:
                self.localise(episode, i)
        return episode

    def localise(self, episode: Episode, b: int) -> None:
        self._play_row(episode, b, self.menu.localiser)

    def _allowed(self, episode: Episode, b: int) -> tuple[list[bool], list[bool]]:
        """``(families, menu rows)`` patient ``b`` may still scan."""
        preset, left = episode.presets[b], self.menu.limits.budget_s - episode.used[b]
        full = len(episode.slots[b]) >= self.n_slots
        # A family sets no contrast agent: after it, only the menu's later scans remain.
        spent = sum(episode.takes[b]) >= self.max_scans
        families = [
            not (full or spent)
            and episode.minutes[b] < 0
            and self.values(f, preset, [0.0] * self.params, left) is not None
            for f in self.families
        ]
        keys = {key for key, _, _ in episode.slots[b]}
        rows = [
            (not full or ("row", i) in keys)
            and self.menu.allowed(preset, i, episode.used[b], episode.minutes[b])
            for i in range(len(self.menu.names))
        ]
        return families, rows

    def valid(self, episode: Episode) -> torch.Tensor:
        out = []
        for b in range(len(episode.presets)):
            row = [False] * self.total
            if episode.done[b]:
                row[self.stop] = True
            elif not episode.chosen[b]:
                row[self.stop + 1 : self.scanner_end] = [True] * len(self.menu.presets)
            else:
                families, rows = self._allowed(episode, b)
                row[: self.stop] = families
                row[self.actions :] = rows
                row[self.stop] = self.menu.limits.allow_stop or not any(families)
                if self.redo:
                    row[self.actions - 1] = can_redo(self, episode, b)
            out.append(row)
        return torch.tensor(out, device=self.device)

    def _write(self, family: str, values: dict[str, float]) -> str:
        """The protocol of one setting, under a name its values give it."""
        text = repr((family, sorted(values.items())))
        name = f"{family}-{hashlib.sha1(text.encode()).hexdigest()[:12]}"
        if name in self._written:  # reused: an open episode reads it, so it is the newest
            self._written.remove(name)
            self._written.append(name)
        elif name not in self.menu.config.protocols:
            self.menu.scanner.add_protocol(name, self.ranges[family].protocol(family, values))
            if (slice_mm := values.get("slice_mm")) is not None:
                self.slices[name] = slice_mm
            self._written.append(name)
            while len(self._written) > self._kept:
                old = self._written.pop(0)
                self.menu.scanner.drop_protocol(old)
                self.slices.pop(old, None)
        return name

    def _acquire(
        self, episode: Episode, b: int, key: tuple, protocol: str, lines: list[int], seconds: float,
        again: Callable[[], None],
    ) -> int:  # fmt: skip
        """One scan of ``protocol``, ``seconds`` long, into the slot of ``key``; ``again`` repeats
        the call."""
        patient, preset = episode.patients[b], episode.presets[b]
        slots = episode.slots[b]
        at = next((i for i, slot in enumerate(slots) if slot[0] == key), len(slots))
        repeat = int(episode.averages[b, at]) if at < len(slots) else 0
        repeat += episode.thrown[b].get(key, 0)
        keep_last(self, episode, b, at, seconds, again)
        cache = (*patient, preset, protocol, repeat)
        noise = self.menu.seed("noise", cache, 0)
        try:
            scan = self._cached(cache, patient, preset, protocol, lines, noise)
        except ValueError as exc:  # the probe tried the ends of the ranges only
            what = f"menu row {protocol}" if key[0] == "row" else f"{key[0]} {dict(key[1:])}"
            raise ValueError(
                f"scan_agent: {what} cannot be played for {patient} on scanner {preset!r}: {exc}"
            ) from exc
        if at == len(slots):
            slots.append((key, protocol, scan))
            episode.slot_seconds[b].append(0.0)
        episode.slot_seconds[b][at] += seconds
        self._add(episode, b, at, scan)
        return at

    def _play_row(self, episode: Episode, b: int, row: int) -> None:
        name, preset = self.menu.names[row], episode.presets[b]
        lines, seconds = self.menu.lines[preset, row], self.menu.seconds[preset, row]
        again = partial(self._play_row, episode, b, row)
        at = self._acquire(episode, b, ("row", row), name, lines, seconds, again)
        if row == self.menu.localiser:  # noise-free, so this scan's serves the truth
            self._shadings[(*episode.patients[b], preset)] = episode.slots[b][at][2].shading
        episode.row_takes[b][row] += 1
        family = self.menu.rows[name].scan.family
        if family in self.families:
            episode.takes[b][self.families.index(family)] += 1
        episode.used[b] += self.menu.seconds[preset, row]
        if (minutes := self.menu.rows[name].scan.contrast_minutes) is not None:
            episode.minutes[b] = minutes

    def _play_setting(self, episode: Episode, b: int, f: int, fractions: list[float]) -> None:
        family, preset = self.families[f], episode.presets[b]
        limits = self.menu.limits
        values = self.values(family, preset, fractions, limits.budget_s - episode.used[b])
        assert values is not None  # masked by valid()
        name = self._write(family, values)
        lines = self.offers.variant(preset, family, values).lines
        protocol = self.menu.config.protocols[name]
        seconds = scan_seconds(protocol, len(lines))
        field = self.menu.scanner.field_t(preset)
        heat = 0.0 if limits.sar_max is None else relative_sar(protocol, field, limits.pulse_ms)
        if episode.used[b] + seconds > limits.budget_s + 1e-6 or (
            limits.sar_max is not None and heat > limits.sar_max * (1 + 1e-9)
        ):
            raise RuntimeError(f"scan_agent: {family} {values} left the limits")
        key = (family, *sorted(values.items()))
        self._play_written(episode, b, f, key, name, lines, seconds)

    def _play_written(
        self, episode: Episode, b: int, f: int, key: tuple, name: str, lines: list[int], seconds: float
    ) -> None:
        again = partial(self._play_written, episode, b, f, key, name, lines, seconds)
        self._acquire(episode, b, key, name, lines, seconds, again)
        episode.takes[b][f] += 1
        episode.used[b] += seconds

    def step(self, episode: Episode, actions: list[int], draws: Any = None) -> list[float]:
        """``draws [B][D]`` are fractions in ``[0, 1]`` of each continuous action."""
        valid = self.valid(episode).tolist()
        spent = []
        for row in valid:  # the fixed baseline stops once no row of its own fits
            row[self.stop] = row[self.stop] or not any(row[self.actions :])
        for b, action in enumerate(actions):
            if not valid[b][action]:
                raise ValueError(f"scan_agent: action {action} is masked for patient {b}")
            before = episode.used[b]
            scanner_choice = self.stop < action < self.scanner_end
            if episode.done[b]:
                pass
            elif action == self.stop:
                episode.done[b] = True
            elif scanner_choice:
                episode.presets[b] = self.menu.presets[action - self.stop - 1]
                episode.chosen[b] = True
                self.localise(episode, b)
            elif self.scanner_end <= action < self.actions:
                redo(episode, b)
            elif action >= self.actions:
                self._play_row(episode, b, action - self.actions)
            else:
                self._play_setting(episode, b, action, draws[b])
            spent.append(0.0 if scanner_choice else (episode.used[b] - before) / 60.0)
        for b in range(len(episode.presets)):
            if episode.chosen[b] and not episode.done[b]:
                families, rows = self._allowed(episode, b)
                more = any(families) or any(rows) or can_redo(self, episode, b)
                episode.done[b] = not more
        return spent

    def observe(self, episode: Episode) -> dict[str, Any]:
        return observe_slots(self, episode)

    def references(self, episode: Episode) -> torch.Tensor:
        """One per slot, zeros for a patient with fewer."""
        k, n = max(1, max(len(s) for s in episode.slots)), self.menu.config.matrix
        out = episode.kspace.new_zeros((len(episode.slots), k, n, n), dtype=torch.float32)
        for b, slots in enumerate(episode.slots):
            for i, (_, _, scan) in enumerate(slots):
                out[b, i] = scan.combine(scan.reference)[0]
        return out
