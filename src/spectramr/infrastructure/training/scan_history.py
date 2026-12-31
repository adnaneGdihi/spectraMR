"""The scans a patient has had, as a set the policy reads: one vector a scan, encoded one by one
and pooled, so the order of the scans and the padding do not matter. SIMULATED data.
"""

from __future__ import annotations

from typing import Any, get_args

import torch
from torch import nn

from spectramr.config.schemas.data.scanner_twin_families import FAMILY_ROWS
from spectramr.config.schemas.data.scanner_twin_phase_contrast import FAMILY as PHASE_CONTRAST
from spectramr.config.schemas.data.scanner_twin_protocol import ScannerTwinProtocolSchema
from spectramr.config.schemas.data.scanner_twin_trajectories import NONCARTESIAN
from spectramr.models.multi_param.acquisition_embedding import AcquisitionEmbedding

__all__ = ["HISTORY_EXTRAS", "ScanSetEncoder", "history_of"]

# No session plays phase_contrast and no agent a trajectory (ScanMenu refuses them); a wider code
# would refuse the checkpoints of existing agents.
_FAMILIES: tuple[str, ...] = tuple(
    name
    for name in get_args(ScannerTwinProtocolSchema.model_fields["family"].annotation)
    if name not in (PHASE_CONTRAST, *NONCARTESIAN, *FAMILY_ROWS)
)
#: After the 12 of ``acquisition_vector``: family, log TR, log TE, log2 averages, share of the
#: scan-time budget, log SNR.
HISTORY_EXTRAS = len(_FAMILIES) + 5


def history_of(env: Any, episode: Any, observation: dict[str, Any]) -> torch.Tensor:
    """``[B, env.history_slots, 12 + HISTORY_EXTRAS + 1]``, the last entry 1 for a scan had.

    Everything is read from the settings and the acquired images; no tissue truth.
    """
    vectors = observation["acquisition_vector"]
    b, n = vectors.shape[:2]
    images, present = observation["observed_contrasts"], observation["present"]
    had = env.scans_of(episode)
    family = [[_FAMILIES.index(f) for f, _ in row] + [0] * (n - len(row)) for row in had]
    seconds = [[s for _, s in row] + [0.0] * (n - len(row)) for row in had]
    averages = torch.stack(
        [r["averages"].to(vectors) for r in observation["acquisition_params"]], dim=1
    )
    snr = images.mean((-2, -1)) / vectors[..., 10].clamp_min(1e-6)
    extras = [
        torch.nn.functional.one_hot(torch.tensor(family, device=vectors.device), len(_FAMILIES)).to(
            vectors
        ),
        vectors[..., 0:2].clamp_min(1e-4).log10(),
        averages.clamp_min(1.0).log2()[..., None],
        vectors.new_tensor(seconds)[..., None] / env.menu.limits.budget_s,
        snr.clamp_min(1e-3).log10()[..., None],
    ]
    out = torch.cat([vectors, *extras, present[..., None]], dim=-1)
    out = out * present[..., None]
    return torch.cat([out, out.new_zeros(b, env.history_slots - n, out.shape[-1])], dim=1)


class ScanSetEncoder(nn.Module):
    """``history_of`` to ``[B, out_channels]``: the acquisition embedding of each scan, its sum
    and its maximum over the scans had. ``further``: columns an arm adds (:mod:`.scan_history_extra`)."""

    def __init__(self, width: int = 8, hidden: int = 32, further: int = 0) -> None:
        super().__init__()
        self.embed = AcquisitionEmbedding(width, hidden, extras=HISTORY_EXTRAS + further)
        self.out_channels = 2 * (width + 1)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        b, n = history.shape[:2]
        present = history[..., -1]
        code = self.embed(history[..., :-1], present, (1, 1))[:, :, 0, 0].view(b, n, -1)
        code = torch.relu(code)  # 0, an absent scan, is then neutral in the maximum
        return torch.cat([code.sum(1) / 4.0, code.amax(1)], dim=1)
