"""Run a bench bundle on a runtime (SPEC-LIFECYCLE-001 Q8): CPU / ONNX Runtime only here."""

import hashlib
import itertools
import json
import resource

import numpy as np
import torch

from spectramr.core.compute_device import resolve_torch_device
from spectramr.data.io_strategies import load_tensor_from_file
from spectramr.domain.exceptions import ConfigurationError
from spectramr.exports.bench.bundle import BenchBundle
from spectramr.exports.bench.capability import default_binding, probe_capabilities
from spectramr.exports.bench.event_plan import plan_events
from spectramr.exports.bench.latency import time_callable
from spectramr.exports.bench.passes import run_passes
from spectramr.exports.bench.power import get_power_backend
from spectramr.exports.bench.power_papi import PACKAGE_ENERGY_EVENT
from spectramr.exports.bench.report import BenchReport

try:
    import onnxruntime as ort

    HAVE_ONNXRUNTIME = True
except ImportError:
    ort = None
    HAVE_ONNXRUNTIME = False

RUNTIMES = ("ort",)
WARMUP_RUNS = 3
TIMED_RUNS = 20


def _psnr_by_site(out: torch.Tensor, ref: torch.Tensor, sites: list[str]) -> dict[str, float]:
    """Mean PSNR (peak = reference max abs) of each site's slices against the FP32 reference."""
    dims = tuple(range(1, ref.ndim))
    mse = (out - ref).pow(2).mean(dim=dims).clamp_min(1e-20)
    peak = ref.abs().amax(dim=dims)
    psnr = 10 * torch.log10(peak.pow(2) / mse)
    labels = np.asarray(sites)
    return {s: float(psnr[torch.from_numpy(labels == s)].mean()) for s in sorted(set(sites))}


def run_bench(
    bundle: BenchBundle,
    runtime: str,
    device: str | None,
    power: str,
    papi_events: tuple[str, ...] = (),
    single_run: bool = False,
) -> BenchReport:
    """Time ``bundle`` on ``runtime`` (``ort`` only; ``trt`` and ``torch`` raise) and fill G13.

    The device resolves through ``core.compute_device.resolve_torch_device``; CPU only when
    ``device`` is ``"cpu"``. ``power_*`` is ``None`` with ``power_unavailable_reason`` unless the
    backend read a sensor (``fake`` is a test double; an unreadable sensor is not an error). ``peak_memory_mb`` is the process peak RSS.

    Before sampling, the host is probed and ``papi_events`` (plus the ``papi`` backend's energy
    event) are planned into compatible passes; the workload runs once per pass, latency and power
    come from pass 0, and ``single_run`` refuses whatever does not fit pass 0. A power event the
    plan refused leaves ``power_*`` null with that reason.

    SPEC-LIFECYCLE-001 Q8. Cost class: one ORT call per slice per timed run per pass; no device syncs.

    Raises:
        AcceleratorRequiredError: No accelerator and ``device`` is not ``"cpu"``.
        ConfigurationError: ``power`` or ``runtime`` is unknown, or the runtime is unavailable.
    """
    decision = resolve_torch_device(device, pipeline="benchmark", source="bench")
    if runtime not in RUNTIMES:
        raise ConfigurationError(
            f"unsupported runtime {runtime!r}; expected one of {RUNTIMES} "
            "(trt and torch are not implemented: no Jetson)"
        )
    if not HAVE_ONNXRUNTIME:
        raise ConfigurationError("runtime 'ort' needs the onnxruntime package")
    if decision.accelerated:
        raise ConfigurationError(f"device {decision.device!r}: only the CPU provider is wired")
    backend = get_power_backend(power)

    model_bytes = bundle.model_path.read_bytes()
    session = ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    slices = load_tensor_from_file(bundle.slices_path).numpy()
    reference = load_tensor_from_file(bundle.reference_path)
    sites = json.loads(bundle.sites_path.read_text())
    cycle = itertools.cycle(slices)

    wanted = (*((PACKAGE_ENERGY_EVENT,) if power == "papi" else ()), *papi_events)
    binding = default_binding()
    probe = probe_capabilities(binding, wanted)
    plan = plan_events(wanted, binding, probe, single_run)
    refusal = plan.refused.get(PACKAGE_ENERGY_EVENT) if power == "papi" else None
    if refusal:
        backend = None

    stats, watts, plan = run_passes(
        plan,
        binding,
        backend,
        lambda: time_callable(
            lambda: session.run(None, {in_name: next(cycle)}), WARMUP_RUNS, TIMED_RUNS
        ),
    )
    measured = backend is not None and backend.measured and watts is not None
    reason = None
    if not measured:
        reason = (
            f"PAPI plan refused {PACKAGE_ENERGY_EVENT}: {refusal}"
            if refusal
            else backend.unavailable_reason or f"power backend {power!r} gave no reading"
        )
    outputs = torch.from_numpy(np.stack([session.run(None, {in_name: s})[0] for s in slices]))
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return BenchReport(
        runtime=runtime,
        device=decision.device,
        engine_hash=hashlib.sha256(model_bytes).hexdigest(),
        latency_p50_ms=stats.p50_ms,
        latency_p95_ms=stats.p95_ms,
        latency_mean_ms=stats.mean_ms,
        peak_memory_mb=kb / 1024,
        power_mean_w=watts.mean_w if measured else None,
        power_peak_w=watts.peak_w if measured else None,
        psnr_db_by_site=_psnr_by_site(outputs, reference, sites),
        power_unavailable_reason=reason,
        capabilities=probe,
        event_plan=plan,
    )
