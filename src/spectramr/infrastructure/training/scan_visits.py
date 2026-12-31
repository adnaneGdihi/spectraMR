"""A simulated patient who comes back (``scan_agent.visits``): the disease at each visit, and how an
episode goes on to the next one. A patient of an episode is then ``(split, class, index, visit)``.
All data is SIMULATED."""

from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace
from typing import Any

import torch

from spectramr.config.schemas.data.scanner_twin_course import course_kinds
from spectramr.config.schemas.data.scanner_twin_course_diseases import check_course_diseases
from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_course import course_visits, draw_between
from spectramr.data.plane.datasets._scanner_twin_course_diseases import require_courses
from spectramr.data.plane.datasets._scanner_twin_ids import patient_seed_of, volunteer_of

__all__ = ["VisitCourses", "begin_next"]

_KEPT = 64  # (patient, preset) whose maps at every visit stay on the device


def _healthy(patient_class: str) -> bool:
    return patient_class.split("+")[0].split("/")[1] == "healthy"


class VisitCourses:
    """The object maps of each patient at each visit. A healthy patient does not change, which a
    policy must learn to tell from a small change."""

    def __init__(self, visits: Any, menu: Any) -> None:
        self.count, self.course, self.menu = visits.count, visits.course, menu
        self._maps: OrderedDict[tuple, list] = OrderedDict()
        classes = menu.config.patients
        ill = [c for c in classes if not _healthy(c)]
        if not ill:
            raise ValueError(
                "scan_agent.visits: every class of data.scanner_twin.patients is healthy, so "
                "nothing changes between visits"
            )
        check_course_diseases(self.course, {kind for c in ill for kind in course_kinds(c)})
        low, high = self.course.interval_days
        whole = (low * (self.count - 1), high * (self.count - 1))
        course = self.course.model_copy(update={"interval_days": whole})
        require_courses(SimpleNamespace(item="course", patients=ill, course=course))
        for name in ill:  # what the library cannot develop is refused here, not mid-training
            seed = patient_seed_of(menu.plan, "train", name, 0)
            volunteer = volunteer_of(menu.scanner, menu.plan, "train", name, 0)
            self.maps(("train", name, 0, 0), menu.default_preset, seed, volunteer)

    def schedule(self, patient: tuple) -> tuple[list[int], str]:
        """``(day of each visit from the start of the course, treatment)``."""
        gen = generator_from_seed(self.menu.seed("visits", patient[:3], 0))
        days = [max(1, round(draw_between(gen, self.course.now_days)))]
        for _ in range(self.count - 1):
            days.append(days[-1] + max(1, round(draw_between(gen, self.course.interval_days))))
        pick = int(torch.randint(len(self.course.treatments), (1,), generator=gen))
        return days, self.course.treatments[pick]

    def day(self, patient: tuple) -> int:
        """Days from the first visit to that of ``patient``."""
        days, _ = self.schedule(patient)
        return days[patient[3]] - days[0]

    def maps(self, patient: tuple, preset: str, seed: int, volunteer: str | None) -> Any:
        key = (*patient[:3], preset)
        if key not in self._maps:
            name, scanner = patient[1], self.menu.scanner
            if _healthy(name):
                states = [scanner.render(name, seed, volunteer, preset)] * self.count
            else:
                after, treatment = self.schedule(patient)
                states = course_visits(
                    scanner, self.course, patient_class=name, patient_seed=seed, preset=preset,
                    volunteer=volunteer, after=after, treatment=treatment,
                )[0][1:]  # fmt: skip
            self._maps[key] = states
            while len(self._maps) > _KEPT:
                self._maps.popitem(last=False)
        self._maps.move_to_end(key)
        return self._maps[key][patient[3] if len(patient) > 3 else 0]


def begin_next(env: Any, episode: Any, b: int) -> None:
    """Patient ``b`` comes back to the same scanner with a new time budget; the localiser is played."""
    *person, visit = episode.patients[b]
    episode.patients[b] = (*person, visit + 1)
    for held in (episode.kspace, episode.mask, episode.coils, episode.noise, episode.averages):
        held[b] = 0
    episode.notes[b] = 0
    episode.used[b], episode.done[b], episode.minutes[b] = 0.0, False, -1.0
    episode.takes[b] = [0] * len(episode.takes[b])
    episode.last[b] = None
    if episode.slots:  # free settings
        episode.slots[b], episode.slot_seconds[b], episode.thrown[b] = [], [], {}
        episode.row_takes[b] = [0] * len(episode.row_takes[b])
    env.localise(episode, b)
