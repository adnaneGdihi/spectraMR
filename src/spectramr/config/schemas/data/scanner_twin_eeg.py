"""``data.scanner_twin.functional.eeg``: the EEG recorded during a BOLD run. SIMULATED; what is unset has the
size that ``spectramr_io.eeg_fmri`` gives it, and most of those are its ASSUMPTIONS."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from spectramr.config.schemas.data.scanner_twin_paradigm import Positive, Size
from spectramr.config.schemas.data.scanner_twin_trajectories import PLANAR

__all__ = ["ScannerTwinEegSchema", "check_eeg"]

_FROZEN = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)


class ScannerTwinEegSchema(BaseModel):
    """The electrodes, the rhythm that the task lowers, and what scanner and heart add to it. A size may
    be a range, drawn per run."""

    model_config = _FROZEN

    rr_ms: Positive = Field((800.0, 1100.0), description="Time from heartbeat to heartbeat.")
    condition: int = Field(0, ge=0, description="Condition of the paradigm that lowers the rhythm.")
    channels: int | None = Field(None, ge=1, description="Electrodes.")
    rate_hz: float | None = Field(None, ge=50, description="Samples a second of each.")
    alpha_hz: Positive | None = Field(None, description="Frequency of the rhythm.")
    alpha_uv: Positive | None = Field(None, description="Its amplitude at rest.")
    alpha_spread: Size | None = Field(None, description="How far the amplitude wanders, a share.")
    alpha_width_hz: Size | None = Field(None, description="How far the frequency wanders.")
    suppression: Size | None = Field(None, description="Share that full activity takes away.")
    loop_cm2: Size | None = Field(None, description="Area between the wires of an electrode.")
    offset_mm: Size | None = Field(None, description="Of the electrodes from the isocentre.")
    pulse_uv: Size | None = Field(None, description="Size of the artefact of a heartbeat.")
    pulse_spread: Size | None = Field(None, description="Its change from beat to beat, a share.")
    noise_uv: Size | None = Field(None, description="Noise of the recorder.")
    clock_ppm: float | None = Field(
        None, description="How much faster the clock of the recorder runs than the scanner's."
    )

    def setup(self) -> dict[str, Any]:
        """The stated options of the library's ``EegSetup``."""
        return self.model_dump(exclude={"rr_ms", "condition"}, exclude_none=True)

    def require_condition(self, held: int, where: str) -> None:
        """Refuse a condition beyond the ``held`` ones of the task."""
        if self.condition >= held:
            raise ValueError(f"{where}.condition: {self.condition}, and the paradigm has {held}")


def check_eeg(config: Any) -> None:
    """Refuse a run that the library records no EEG of."""
    row = config.functional
    if (eeg := row.eeg) is None:
        return
    where = "scanner_twin.functional.eeg"
    if not row.paradigm.takes_regions:
        raise ValueError(f"{where} needs a task: a rest has no activity that lowers the rhythm")
    eeg.require_condition(row.paradigm.condition_count, where)
    if slow := [name for name, p in config.protocols.items() if p.family not in PLANAR]:
        raise ValueError(f"{where} needs an echo_planar protocol, whose slices recur; not {slow}")
