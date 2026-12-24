"""Run the measured workload once per planned pass (SPEC-LIFECYCLE-001 Q8).

Cost class: host-side; ``max(1, len(plan.passes))`` workload runs, one PAPI start/stop per pass.
Latency and power come from pass 0 only; later passes exist to read their counters.
"""

from collections.abc import Callable
from typing import Any

from spectramr.exports.bench.capability import PapiBinding
from spectramr.exports.bench.event_plan import EventPlan, PassPlan
from spectramr.exports.bench.power import PowerBackend, PowerStats


def _counted(
    binding: PapiBinding | None, events: list[str], workload: Callable[[], Any]
) -> tuple[Any, dict[str, float], str | None]:
    """Run ``workload`` under one EventSet of ``events``; it runs even if PAPI setup fails."""
    eventset, reason = None, None
    if events and binding is not None:
        try:
            eventset = binding.low.create_eventset()
            for e in events:
                binding.low.add_named_event(eventset, e)
            binding.low.start(eventset)
        except Exception as exc:  # pypapi raises its own PapiError family
            eventset, reason = None, f"PAPI start failed: {exc}"
    result = workload()
    if eventset is None:
        return result, {}, reason or ("no PAPI events planned" if not events else "no binding")
    try:
        counts = binding.low.stop(eventset)
    except Exception as exc:
        return result, {}, f"PAPI stop failed: {exc}"
    return result, dict(zip(events, map(float, counts), strict=True)), None


def run_passes(
    plan: EventPlan,
    binding: PapiBinding | None,
    backend: PowerBackend | None,
    workload: Callable[[], Any],
) -> tuple[Any, PowerStats | None, EventPlan]:
    """Return pass 0's workload result, its power (``None`` without a backend) and the plan filled."""
    planned = plan.passes or [PassPlan(index=0, events=[], measured={}, not_measured_reason="-")]
    done, first, watts = [], None, None
    for p in planned:
        if p.index == 0 and backend is not None:
            backend.start()
        result, values, reason = _counted(binding, p.events, workload)
        if p.index == 0:
            first = result
            watts = backend.stop() if backend is not None else None
        if p.events:
            done.append(p.model_copy(update={"measured": values, "not_measured_reason": reason}))
    return first, watts, plan.model_copy(update={"passes": done})
