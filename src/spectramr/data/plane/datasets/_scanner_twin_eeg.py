"""The EEG of a ``series`` item: what the electrodes record while the volumes are scanned, and the truth of
each part of it. ``spectramr_io.eeg_fmri`` makes both. All data is SIMULATED."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

import torch

from spectramr.core.seeding import generator_from_seed
from spectramr.data.plane.datasets._scanner_twin_library import part
from spectramr.data.plane.datasets._scanner_twin_ranges import between
from spectramr.data.plane.datasets._twin_generators import derived_seed

__all__ = ["eeg_keys"]


def eeg_keys(
    row: Any, plan: Any, spec: Any, item_seed: int, device: torch.device
) -> dict[str, Any]:
    """The recording of the run ``plan`` with the activation ``spec``, both the library's; ``row`` is
    ``functional``. Empty without ``functional.eeg``."""
    if row.eeg is None:
        return {}
    knob = "functional.eeg"
    library = part(knob, "eeg_fmri", ("EegSetup", "record_eeg"))
    beats = part(knob, "heart_rhythm", ("Heartbeat",))
    seed = derived_seed(item_seed, "eeg")
    gen = generator_from_seed(seed)
    own = {k: v if isinstance(v, int) else between(v, gen) for k, v in row.eeg.setup().items()}
    setup = library.EegSetup(**own)
    heart = beats.Heartbeat(between(row.eeg.rr_ms, gen), start=between((0.0, 1.0), gen))
    eeg = library.record_eeg(
        plan, spec, slices=row.slices, slice_mm=row.slice_mm, heartbeat=heart, seed=seed, setup=setup,
        condition=row.eeg.condition, device=device,
    )  # fmt: skip
    # Marks on the samples, since the number of beats differs between items.
    waves = torch.zeros_like(eeg.alpha_uv)
    at = (torch.tensor(eeg.r_waves_s, dtype=torch.float64) * eeg.rate_hz).round().long()
    waves[at.clamp(max=len(waves) - 1).to(waves.device)] = 1.0
    return {
        "eeg_uv": eeg.signal_uv,
        "eeg_brain_uv": eeg.brain_uv,
        "eeg_gradient_uv": eeg.gradient_uv,
        "eeg_pulse_uv": eeg.pulse_uv,
        "eeg_alpha_uv": eeg.alpha_uv,
        "eeg_weights": eeg.weights,
        "eeg_r_waves": waves,
        "eeg_slice_onsets_s": waves.new_tensor(eeg.slice_onsets_s),
        "eeg_rate_hz": waves.new_tensor(eeg.rate_hz),
        "metadata": {"eeg": json.dumps({"rr_ms": heart.rr_ms, **asdict(setup)}, sort_keys=True)},
    }
