"""Plan PAPI events into compatible passes before measuring (SPEC-LIFECYCLE-001 Q8, G13).

Events share a pass only if one PAPI EventSet accepts them together (same component, enough
hardware counters, no counter-register conflict); the rest go to further passes, the harness runs
the workload once per pass, and an event no pass can hold is refused with its reason. Cost class:
host-side, once per bench (one EventSet probe per event); nothing runs per iteration.
"""

import contextlib
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator

from spectramr.exports.bench.capability import CapabilityProbe, PapiBinding, explain_denial

MAX_PASSES = 4
NOT_RUN = "planned, not yet run"


class PassPlan(BaseModel):
    """One workload run: its events, and the values read or why they were not."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int
    events: list[str]
    measured: dict[str, float]
    not_measured_reason: str | None

    @model_validator(mode="after")
    def _reason_unless_all_measured(self) -> Self:
        if set(self.measured) != set(self.events) and not self.not_measured_reason:
            raise ValueError("a pass that did not read all its events states why")
        return self


class EventPlan(BaseModel):
    """Which counters run in which pass and which were refused; every requested event is placed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    requested: list[str]
    passes: list[PassPlan]
    refused: dict[str, str]
    max_passes: int
    single_run: bool

    @model_validator(mode="after")
    def _every_event_placed_once(self) -> Self:
        placed = [e for p in self.passes for e in p.events]
        if sorted(placed + list(self.refused)) != sorted(self.requested):
            raise ValueError("each requested event is in exactly one pass or refused")
        if len(self.passes) > self.max_passes:
            raise ValueError(f"{len(self.passes)} passes exceed the cap of {self.max_passes}")
        return self


def _counts_against_hw(event: str) -> bool:
    return ":::" not in event  # component events (rapl:::, nvml:::) do not use core counters


def plan_events(
    requested: tuple[str, ...],
    binding: PapiBinding | None,
    probe: CapabilityProbe,
    single_run: bool = False,
    max_passes: int = MAX_PASSES,
) -> EventPlan:
    """Greedy first-fit of the available events into EventSets; refusals carry their reason."""
    events = list(dict.fromkeys(requested))
    cap = 1 if single_run else max_passes
    refused: dict[str, str] = {}
    usable = []
    for e in events:
        found = probe.papi_events.get(e)
        if found is not None and found.value:
            usable.append(e)
        else:
            refused[e] = found.reason if found and found.reason else "event was not probed"
    sets: list[tuple[object, list[str]]] = []
    hw = probe.num_hw_counters.value
    selinux = probe.selinux_mode.value
    try:
        for e in usable:
            why = []
            for eventset, held in sets:
                full = isinstance(hw, int) and sum(map(_counts_against_hw, held)) >= hw
                if full and _counts_against_hw(e):
                    why.append(f"more events than the {hw} hardware counters")
                    continue
                try:
                    binding.low.add_named_event(eventset, e)
                except Exception as exc:  # pypapi raises its own PapiError family
                    why.append(f"conflicts with {held}: {explain_denial(exc, selinux)}")
                    continue
                held.append(e)
                break
            else:
                if len(sets) >= cap:
                    kind = "single run requested" if single_run else f"pass cap {cap} reached"
                    refused[e] = f"{kind}; {'; '.join(why)}"
                    continue
                try:
                    eventset = binding.low.create_eventset()
                    sets.append((eventset, []))
                    binding.low.add_named_event(eventset, e)
                except Exception as exc:
                    refused[e] = f"cannot be counted even alone: {explain_denial(exc, selinux)}"
                    continue
                sets[-1][1].append(e)
    finally:
        for eventset, _ in sets:
            with contextlib.suppress(Exception):  # best-effort teardown of probe EventSets
                binding.low.cleanup_eventset(eventset)
                binding.low.destroy_eventset(eventset)
    passes = [
        PassPlan(index=i, events=held, measured={}, not_measured_reason=NOT_RUN)
        for i, (_, held) in enumerate(s for s in sets if s[1])
    ]
    return EventPlan(
        requested=events, passes=passes, refused=refused, max_passes=cap, single_run=single_run
    )
