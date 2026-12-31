"""A disease course as network tensors, its two baselines and the scores all three are given.

The network reads and returns log maps (:data:`COURSE_MAPS`) and the lesion as a
logit, so returning its input is the no-change forecast.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from spectramr.infrastructure.physics.signal_models.spin_echo_maps import spin_echo_signal

from .multi_param_terms import MAP_UNITS

__all__ = [
    "COURSE_MAPS",
    "LESION_LOGIT",
    "baselines",
    "changed_voxels",
    "course_state",
    "maps_of",
    "scan_error",
]

#: The maps of ``data.scanner_twin.item: course``, in channel order.
COURSE_MAPS = ("t1", "t2", "pd", "adc")
#: Logit of a voxel wholly inside the lesion; outside it is the negative.
LESION_LOGIT = 4.0
#: A voxel changed when a map's log moved by more than this, or the lesion did.
_CHANGED = 0.1
_FLOOR = 1e-3


def _units(maps: torch.Tensor) -> torch.Tensor:
    return maps.new_tensor([MAP_UNITS[name] for name in COURSE_MAPS])[None, :, None, None]


def course_state(maps: torch.Tensor, lesion: torch.Tensor) -> torch.Tensor:
    """``[B, 5, H, W]`` from maps ``[B, 4, H, W]`` in :data:`COURSE_MAPS` order and the lesion mask."""
    logs = (maps / _units(maps)).clamp_min(_FLOOR).log()
    return torch.cat([logs, LESION_LOGIT * (2.0 * lesion - 1.0)], dim=1)


def maps_of(state: torch.Tensor) -> torch.Tensor:
    """The maps ``[B, 4, H, W]`` in their units from a state's first four channels."""
    return state[:, :4].exp() * _units(state)


def baselines(
    now: torch.Tensor, before: torch.Tensor, days: torch.Tensor, days_before: torch.Tensor
) -> dict[str, torch.Tensor]:
    """No change, and the change since the earlier visit carried on linearly in the state."""
    ratio = (days / days_before).reshape(-1, 1, 1, 1)
    return {"nochange": now, "linear": now + (now - before) * ratio}


def changed_voxels(now: torch.Tensor, later: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    moved = ((later - now)[:, :4].abs() > _CHANGED).any(1, keepdim=True)
    moved = moved | ((later[:, 4:] > 0) != (now[:, 4:] > 0))
    return moved * mask


def scan_error(
    predicted: torch.Tensor,
    later: torch.Tensor,
    mask: torch.Tensor,
    protocols: Sequence[tuple[float, float, float]],
) -> torch.Tensor:
    """NMSE of the noise-free spin-echo images of the predicted maps against the later ones."""

    def images(state: torch.Tensor) -> torch.Tensor:
        return spin_echo_signal(*maps_of(state).split(1, 1), protocols) * mask

    truth = images(later)
    return (images(predicted) - truth).square().sum() / truth.square().sum().clamp_min(1e-12)
