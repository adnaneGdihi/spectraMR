"""What staging did, collected per process and stamped into the run's provenance."""

from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from typing import Any

_GB = 1e9
_RECORDED: list[StageReport] = []
_RECORDED_MUTEX = threading.Lock()


@dataclass(frozen=True)
class StageReport:
    """One staging call. Field order is positional API: new fields go at the end."""

    root: str
    files: int
    copied: int
    reused: int
    bytes_copied: int
    seconds: float
    in_place: bool = False
    evicted: int = 0
    bytes_evicted: int = 0
    versioned: int = 0

    def summary(self) -> str:
        if self.in_place:
            return f"{self.files} file(s) read in place (staging skipped: no space)"
        text = (
            f"{self.files} file(s) under {self.root}: copied {self.copied} "
            f"({self.bytes_copied / _GB:.2f} GB), reused {self.reused}, {self.seconds:.1f}s"
        )
        if self.evicted:
            text += f"; evicted {self.evicted} entr{'y' if self.evicted == 1 else 'ies'}"
        return text


def record(report: StageReport) -> None:
    with _RECORDED_MUTEX:
        _RECORDED.append(report)


def recorded_reports() -> list[StageReport]:
    with _RECORDED_MUTEX:
        return list(_RECORDED)


def clear_recorded_reports() -> None:
    with _RECORDED_MUTEX:
        _RECORDED.clear()


def staging_provenance(cfg: Any) -> dict[str, Any]:
    """The resolved ``data.staging`` knobs plus every staging call this process made.

    Under ``when: during`` also what the copy threads did so far and what was copied before.
    """
    out = {**cfg.model_dump(), "reports": [asdict(r) for r in recorded_reports()]}
    if cfg.when == "during":
        from .background import snapshot, stayed_before

        out |= {"background": snapshot(), "copied_before": stayed_before()}
    return out
