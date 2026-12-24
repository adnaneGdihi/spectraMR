"""The Tier-2 probe's acceleration gate for ``spectramr audit``."""

import argparse
from typing import Any

from spectramr.core.compute_device import AcceleratorRequiredError, resolve_torch_device


def _gate_probe_acceleration(
    args: argparse.Namespace,
    config: Any,
    report: Any,
) -> Any:
    """Tier-2 acceleration gate: the probe must run on a real accelerator.

    The Tier-2 probe's headline value — catching CUDA OOM at the configured
    batch/patch size, and AMP / GradScaler double-unscale traps — **only exists
    on an accelerator**. A CPU probe exercises neither. So a green CPU probe
    certifies "did not crash on CPU", not "this arm will run on the GPU it was
    scheduled for": a facade in the sense of pitfall #16, at the hardware layer.
    (Historically ``--device`` defaulted to ``cpu`` here and the smoke wrapper
    never overrode it, so every Tier-2 probe ever run was the degraded kind.)

    Probe-device resolution: CLI ``--device`` > the config's own
    ``training.device`` > a **declared** ``run.device`` > ``auto``. Defaulting
    to the config's device means the probe exercises the device the *real run*
    will use, not an unrelated one.

    The ``run.device`` leg goes through :func:`spectramr.main._declared_device`
    rather than a plain attribute read, because ``run.device`` carries a schema
    default of ``"cuda"``. Reading the attribute made the chain resolve to
    ``"cuda"`` for *every* arm that declared no device, which left the ``auto``
    leg unreachable and made ``FORCE_CPU`` inert here: the documented
    "CPU, user dictated -> pass (degraded)" row could not be reached, because
    an explicit ``"cuda"`` is the one request ``FORCE_CPU`` may not relax. The
    former fourth leg read the top-level ``device`` attribute, which
    ``RENAMES`` retired with a raise posture -- it is not a schema field, so it
    was always ``None``.

    Returns the ``DeviceDecision``, or ``None`` when the probe is off or cannot
    be accelerated — in the latter case a failing check has been appended to
    ``report`` and the caller must skip the probe.
    """
    if not getattr(args, "probe", False):
        return None

    from spectramr.infrastructure.validation.config_health_checker import (
        HealthCheckResult,
    )
    from spectramr.main import _declared_device

    cli_device = getattr(args, "device", None)
    training_device = getattr(getattr(config, "training", None), "device", None)
    declared_device = _declared_device(config)
    requested = cli_device or training_device or declared_device
    if cli_device:
        source = "cli"
    elif training_device:
        source = "training.device"
    elif declared_device:
        source = "run.device"
    else:
        source = "auto"

    try:
        decision = resolve_torch_device(requested, pipeline="probe", source=source)
    except (AcceleratorRequiredError, ValueError) as exc:
        report.results.append(
            HealthCheckResult(
                passed=False,
                check_name="tier2_probe_accelerated",
                message=f"Tier-2 probe cannot run accelerated: {exc}",
                severity="error",
                category="device",
                yaml_keys=["device", "training.device"],
                fix_hint=(
                    "Run the audit on a GPU node — the probe must exercise the "
                    "device the arm will actually train on, or it cannot catch "
                    "OOM / AMP failures. To deliberately accept a degraded, "
                    "non-accelerated probe, pass `--device cpu` (or set "
                    "FORCE_CPU=true)."
                ),
            )
        )
        return None

    # The probe never reaches seed_everything, so it applies the arm's fp32 policy itself.
    from spectramr.accelerator import resolved_fp32_precision
    from spectramr.core.fp32_precision import apply_fp32_precision

    policy = resolved_fp32_precision(config)
    apply_fp32_precision(policy["allow_tf32"], policy["float32_matmul_precision"])

    if decision.accelerated:
        message = f"Tier-2 probe runs accelerated on {decision.device} (source={decision.source})."
    else:
        # Reached only when the user explicitly dictated CPU. Deliberately NOT a
        # warning: warnings must be actionable, and "you asked for CPU" is not.
        # The degradation is still recorded so triage can tell the two kinds of
        # probe apart.
        message = (
            f"Tier-2 probe runs on CPU by explicit request "
            f"(source={decision.source}). OOM and AMP/GradScaler coverage are "
            "DISABLED — this probe cannot certify the arm will run on a GPU."
        )

    report.results.append(
        HealthCheckResult(
            passed=True,
            check_name="tier2_probe_accelerated",
            message=message,
            severity="info",
            category="device",
            yaml_keys=["device", "training.device"],
        )
    )
    return decision
