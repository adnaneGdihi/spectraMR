"""The scan menu of a policy: what each row costs, what the limits allow, and the twin scanner
that plays it. All data is SIMULATED."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from typing import Any, NamedTuple

import torch

from spectramr.config.schemas.data.scanner_twin_draw import drawn_values
from spectramr.config.schemas.data.scanner_twin_families import FAMILY_ROWS
from spectramr.config.schemas.data.scanner_twin_trajectories import is_noncartesian
from spectramr.core.seed_streams import SeedStream
from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
from spectramr.data.plane.datasets._scanner_twin_limits import within_limits
from spectramr.data.plane.datasets._scanner_twin_play import timing_of
from spectramr.data.plane.datasets._scanner_twin_targets import Timing

from .scan_limits import relative_sar, scan_seconds

__all__ = ["MenuRow", "ScanMenu", "agent_seed"]


def agent_seed(plan: Any, role: str, key: object, draw: int, *, rank: int = 0) -> int:
    """A seed of the scan agent's own draws. It shares the stream of the simulated scans (a stream
    of its own would move the plan digest of every arm), so ``rank`` is part of the key: 0 for what
    every data rank draws alike (a patient's scan, a baseline's plan), its own for the actions."""
    who = f"scan_agent/{role}/{key}/rank{rank}"
    return plan.stream_bits(SeedStream.SCANNER_TWIN_CONDITION, who, draw, bits=62)


class MenuRow(NamedTuple):
    """What :func:`acquisition_vector` reads of a row that may not have been scanned."""

    timing: Timing
    b_value: float
    matrix: int
    noise_std: Any


class ScanMenu:
    """The menu rows take the place of the session's protocols for one twin scanner."""

    def __init__(self, data: Any, agent: Any, plan: Any, device: torch.device) -> None:
        if data.item != "session":
            raise ValueError(f"scan_agent needs data.scanner_twin.item: session, got {data.item!r}")
        ((self.anatomy, _),) = data.protocol_of.items()
        if drawn := drawn_values(data):
            raise ValueError(
                f"scan_agent builds its own conditions from the presets: leave out {drawn}"
            )
        self.rows = dict(agent.menu)
        self.names = list(self.rows)
        if noisy := [n for n, row in self.rows.items() if row.scan.target_averages is not None]:
            raise ValueError(
                f"scan_agent.menu {noisy}: target_averages is not offered, the policy is scored "
                "against noise-free truth"
            )
        if off := [n for n, row in self.rows.items() if is_noncartesian(row.scan)]:
            raise ValueError(f"scan_agent.menu {off}: an agent plays no radial or spiral scan")
        if further := [
            n for n, r in self.rows.items() if r.scan.family in FAMILY_ROWS or r.scan.sequence
        ]:
            raise ValueError(
                f"scan_agent.menu {further}: the time of a menu row is its lines times tr_ms, which "
                "is not that of a protocol with a sequence of its own"
            )
        if estimated := [k for k, s in data.scanners.items() if s.coils.maps != "exact"]:
            raise ValueError(
                f"scan_agent: data.scanner_twin.scanners {estimated} set coils.maps: espirit; an "
                "episode has no first session scan to estimate them from. Set exact"
            )
        #: The menu takes the place of the session's protocols for this scanner alone.
        self.config = data.model_copy(
            update={
                "protocols": {n: row.scan for n, row in self.rows.items()},
                "protocol_of": {self.anatomy: list(self.names)},
            }
        )
        self.scanner = TwinScanner(self.config)
        self.presets_known = list(data.scanners)
        self._written: OrderedDict[tuple, Any] = OrderedDict()
        self.scanner.device = device
        self.plan, self.limits = plan, agent.limits
        self.presets = list(agent.scanners or data.scanners)
        if unknown := sorted(set(self.presets) - set(data.scanners)):
            raise ValueError(f"scan_agent.scanners {unknown} are not in data.scanner_twin.scanners")
        self.choose = agent.scanners is not None and len(agent.scanners) > 1
        self.localiser = self.names.index(agent.localiser)
        for name in self.names:  # the library refuses here what cannot be played
            n = self.scanner.acquired(name)
            row = self.config.protocols[name]
            if row.closed_form:
                self.scanner.sequence(self.anatomy, name, 5.0, list(range(n)))
            else:
                self.scanner.encoded(self.anatomy, name, 5.0, n)
            within_limits(self.scanner, self.anatomy, name, 5.0)
        #: Lines of each row, the same for every patient: the time of a row is known beforehand.
        first = self.presets[0]
        self.lines = {}
        for i, name in enumerate(self.names):
            for preset in data.scanners:
                seed = self.seed("lines", preset, i)
                kept = self.config.protocols[name].acquired_lines
                self.lines[preset, i] = self.scanner.conditions(
                    preset, seed, self.scanner.acquired(name), kept
                )[2]
        self.seconds = {
            (p, i): scan_seconds(self.rows[n].scan, len(self.lines[p, i]), self.rows[n].nex)
            for p in data.scanners
            for i, n in enumerate(self.names)
        }
        self.sar = {
            (p, i): relative_sar(self.rows[n].scan, self.scanner.field_t(p), self.limits.pulse_ms)
            if self.limits.sar_max is not None
            else 0.0
            for p in data.scanners
            for i, n in enumerate(self.names)
        }
        for preset in self.presets:
            if not self.allowed(preset, self.localiser, 0.0, -1.0):
                raise ValueError(
                    f"scan_agent: the localiser {agent.localiser!r} breaks the limits on scanner "
                    f"{preset!r} ({self.seconds[preset, self.localiser]:g} s, relative SAR "
                    f"{self.sar[preset, self.localiser]:.3g})"
                )
        self.min_seconds = min(
            self.seconds[p, i] for p in self.presets for i in range(len(self.names))
        )
        self.default_preset = first

    def ready(self, name: str, slice_mm: float, lines: list[int]) -> None:
        """Hand the scanner the sequence of a menu row written for an earlier patient."""
        if name not in self.rows or not self.config.protocols[name].closed_form:
            return
        n = self.scanner.acquired(name)
        key = (self.anatomy, name, slice_mm, tuple(lines), n)
        if (written := self._written.get(key)) is None:
            written = self.scanner.sequence(self.anatomy, name, slice_mm, lines)
            self._written[key] = written
            while len(self._written) > len(self.rows) * len(self.presets_known):
                self._written.popitem(last=False)
        self._written.move_to_end(key)
        ready: Future = Future()
        ready.set_result(written)
        self.scanner.ahead[key] = ready

    def seed(self, role: str, key: object, draw: int) -> int:
        return agent_seed(self.plan, role, key, draw)

    def allowed(self, preset: str, row: int, used: float, minutes: float) -> bool:
        """Whether the limits let a patient who spent ``used`` seconds take ``row``; ``minutes``
        is the latest contrast-agent time point taken, -1 before the agent."""
        limits, protocol = self.limits, self.rows[self.names[row]].scan
        if used + self.seconds[preset, row] > limits.budget_s + 1e-6:
            return False
        if limits.sar_max is not None and self.sar[preset, row] > limits.sar_max:
            return False
        if minutes < 0:
            return True
        # After the agent, no scan from before it, nor from an earlier time point.
        return protocol.contrast_minutes is not None and protocol.contrast_minutes >= minutes

    def row(self, row: int) -> MenuRow:
        """The nominal timing of a row, for a slot nothing was acquired into."""
        name = self.names[row]
        p, matrix = self.rows[name].scan, self.scanner.acquired(name)
        if p.closed_form:
            return MenuRow(Timing(p.tr_ms, p.te_ms, 0.0, 90.0, 1), p.b_value, matrix, None)
        code = self.scanner.encoded(self.anatomy, name, 5.0, matrix)[1]
        return MenuRow(timing_of(code), code.b_value, matrix, None)
