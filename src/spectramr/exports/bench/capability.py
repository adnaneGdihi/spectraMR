"""Capability probe: what this host can measure, before any sampling (SPEC-LIFECYCLE-001 Q8, G13).

Every field is a :class:`Finding` whose ``reason`` states why a value is unknown, absent or denied;
nothing is inferred from a missing file. Cost class: host-side, once per bench (a few sysfs reads,
one optional ``getenforce`` call, one PAPI query per requested event). Software and permissions:

* SELinux (``/sys/fs/selinux/enforce`` or ``getenforce``; ``absent`` is a state). When enforcing,
  ``perf_event_open`` and powercap reads may be denied; the denial text is the reason. Check
  ``ausearch -m avc -ts recent`` and, where the policy provides it, the boolean that gates perf
  (``getsebool deny_perf_event``; ``setsebool -P deny_perf_event off``, needs root).
* ``/proc/sys/kernel/perf_event_paranoid``: PAPI core counters need <= 2 for user-space counting
  and <= 1 for kernel events (``sysctl kernel.perf_event_paranoid=1``, root).
* powercap RAPL: ``chmod -R a+r /sys/class/powercap/intel-rapl*`` or root (kernel >= 5.10).
* PAPI: libpapi (built with the ``rapl`` component for energy) plus the ``python-papi`` binding
  (``pip install python-papi``); this module only reads PAPI through that binding.
* NVML: the ``pynvml`` package and an NVIDIA driver.

The PAPI calls (``library_init``, ``query_named_event``, ``num_hwctrs``) follow the pypapi
low-level API and are not validated here, where no PAPI is installed.
"""

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, model_validator

from spectramr.exports.bench.power import get_power_backend

SELINUX_ENFORCE = Path("/sys/fs/selinux/enforce")
PERF_PARANOID = Path("/proc/sys/kernel/perf_event_paranoid")
_DENIAL = re.compile(r"permission denied|eacces|eperm|not permitted|avc:", re.IGNORECASE)


class Finding(BaseModel):
    """One probed fact; ``value`` is ``None`` or ``False`` only with a stated ``reason``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    value: str | int | bool | None
    reason: str | None

    @model_validator(mode="after")
    def _reason_when_unknown_or_denied(self) -> Self:
        if (self.value is None or self.value is False) and not self.reason:
            raise ValueError("a null or False finding states its reason")
        return self


class CapabilityProbe(BaseModel):
    """Every field required: a report missing one is rejected, never completed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    selinux_mode: Finding
    perf_event_paranoid: Finding
    rapl: Finding
    nvml: Finding
    papi: Finding
    papi_version: Finding
    num_hw_counters: Finding
    papi_events: dict[str, Finding]


@dataclass(frozen=True)
class PapiBinding:
    """A ``pypapi.papi_low``-shaped module and its ``PAPI_VER_CURRENT``."""

    low: Any
    ver_current: int


def default_binding() -> PapiBinding | None:
    """The installed pypapi binding, or ``None`` (the absence is reported by the probe)."""
    from spectramr.exports.bench import power_papi

    if not power_papi.HAVE_PYPAPI:
        return None
    return PapiBinding(power_papi.papi, power_papi.papi_consts.PAPI_VER_CURRENT)


def explain_denial(exc: BaseException, selinux_mode: str | int | bool | None) -> str:
    """``exc`` as text; a permission denial under SELinux also names the policy to inspect."""
    text = f"{type(exc).__name__}: {exc}"
    if _DENIAL.search(text) and selinux_mode in ("enforcing", "unknown"):
        text += (
            " (SELinux is enforcing or unreadable: check `ausearch -m avc` and the perf boolean)"
        )
    return text


def _selinux() -> Finding:
    try:
        raw = SELINUX_ENFORCE.read_text().strip()
    except FileNotFoundError:
        pass
    except OSError as exc:
        return Finding(value="unknown", reason=f"{SELINUX_ENFORCE} unreadable: {exc}")
    else:
        return Finding(
            value={"1": "enforcing", "0": "permissive"}.get(raw, "unknown"),
            reason=None if raw in ("0", "1") else f"unexpected {SELINUX_ENFORCE} content {raw!r}",
        )
    tool = shutil.which("getenforce")
    if tool is None:
        return Finding(value="absent", reason=f"no {SELINUX_ENFORCE} and no getenforce on PATH")
    try:
        out = subprocess.run([tool], capture_output=True, text=True, timeout=5, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        return Finding(value="unknown", reason=f"getenforce failed: {exc}")
    return Finding(value=out.stdout.strip().lower() or "unknown", reason=None)


def _paranoid() -> Finding:
    try:
        return Finding(value=int(PERF_PARANOID.read_text()), reason=None)
    except (OSError, ValueError) as exc:
        return Finding(value=None, reason=f"{PERF_PARANOID} unreadable: {exc}")


def _backend(name: str) -> Finding:
    reason = get_power_backend(name).probe()
    return Finding(value=reason is None, reason=reason)


def _papi(binding: PapiBinding | None, events: tuple[str, ...], selinux: Finding) -> dict:
    absent = Finding(value=None, reason="the pypapi package is not installed")
    if binding is None:
        return {"papi": Finding(value=False, reason=absent.reason), "papi_version": absent,
                "num_hw_counters": absent,
                "papi_events": {e: Finding(value=False, reason=absent.reason) for e in events}}  # fmt: skip
    low = binding.low
    try:
        v = int(low.library_init(binding.ver_current))
    except Exception as exc:  # pypapi raises its own PapiError family
        why = f"PAPI library_init failed: {explain_denial(exc, selinux.value)}"
        gone = Finding(value=None, reason=why)
        return {"papi": Finding(value=False, reason=why), "papi_version": gone,
                "num_hw_counters": gone,
                "papi_events": {e: Finding(value=False, reason=why) for e in events}}  # fmt: skip
    version = Finding(value=f"{v >> 24 & 0xFF}.{v >> 16 & 0xFF}.{v >> 8 & 0xFF}", reason=None)
    try:
        counters = Finding(value=int(low.num_hwctrs()), reason=None)
    except Exception as exc:  # absent in some bindings, denied under SELinux in others
        counters = Finding(value=None, reason=f"num_hwctrs: {explain_denial(exc, selinux.value)}")
    found = {}
    for event in events:
        try:
            low.query_named_event(event)
            found[event] = Finding(value=True, reason=None)
        except Exception as exc:
            found[event] = Finding(
                value=False, reason=f"unavailable: {explain_denial(exc, selinux.value)}"
            )
    return {"papi": Finding(value=True, reason=None), "papi_version": version,
            "num_hw_counters": counters, "papi_events": found}  # fmt: skip


def probe_capabilities(binding: PapiBinding | None, events: tuple[str, ...]) -> CapabilityProbe:
    """Probe the host once; ``events`` are the PAPI events the bench will ask for."""
    selinux = _selinux()
    return CapabilityProbe(
        selinux_mode=selinux,
        perf_event_paranoid=_paranoid(),
        rapl=_backend("rapl"),
        nvml=_backend("nvml"),
        **_papi(binding, tuple(dict.fromkeys(events)), selinux),
    )
