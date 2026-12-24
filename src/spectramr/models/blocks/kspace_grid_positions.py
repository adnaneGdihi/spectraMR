"""A fixed k-space grid code for attention blocks that are otherwise set operations.

Linear and kernelized attention over flattened bins are permutation-equivariant:
without a positional term the block cannot tell the DC bin from a corner bin. The
code here is the geometry the k-space planes already carry (``ky``, ``kx`` and the
log radius, DC at ``N // 2`` as ``fft2c`` places it), built for the feature-map
size the block runs on, and a learned linear map lifts it into the Q/K width.

This module owns those three coordinates; :mod:`kspace_geometry_encoding` reads
them from here. It also owns the version stamp of the attention blocks whose
function changed with the code, so an older checkpoint fails by name.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from spectramr.domain.exceptions import ConfigurationError

#: Accepted values of an attention block's ``positional`` argument.
POSITIONAL_MODES: tuple[str, ...] = ("none", "kspace_grid")

#: Channels of the fixed code: ``ky``, ``kx``, ``radius``.
GRID_CODE_CHANNELS: int = 3

ATTENTION_ARCH_VERSION = 2
ATTENTION_ARCH_VERSION_KEY = "attention_arch_version"
#: CrossContrastOLMPA's version: v3 replaced its linear kernel by softmax attention.
CROSS_CONTRAST_ARCH_VERSION = 3

_ATTENTION_ARCH_CHANGES: dict[int, str] = {
    2: "adds a k-space grid positional code to the query/key path (and normalises "
    "CC-OLMPA's linear attention)",
    3: "replaces CC-OLMPA's ELU+1 linear-attention kernel by softmax scaled dot-product "
    "attention on signed query/key projections",
}

_GRID_CODE_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}


def validate_positional(mode: str, owner: str) -> str:
    """Return ``mode`` when it is a known positional mode, else raise."""
    if mode not in POSITIONAL_MODES:
        raise ValueError(
            f"{owner}: unknown positional {mode!r}; expected one of {list(POSITIONAL_MODES)}."
        )
    return mode


def grid_coordinate_planes(
    height: int, width: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """``[3, H, W]`` ky (along W), kx (along H) and log-radius planes, cached per grid.

    Built on ``device`` and outside inference mode, so a first call from a
    validation pass cannot cache a tensor that training later fails to save.
    """
    key = (int(height), int(width), str(device), dtype)
    hit = _GRID_CODE_CACHE.get(key)
    if hit is None:
        with torch.inference_mode(False), torch.no_grad():
            cy, cx = height // 2, width // 2
            dy = torch.arange(height, device=device, dtype=torch.float64) - cy
            dx = torch.arange(width, device=device, dtype=torch.float64) - cx
            kx = (dy / max(cy, 1))[:, None].expand(height, width)
            ky = (dx / max(cx, 1))[None, :].expand(height, width)
            r = torch.sqrt(dy[:, None] ** 2 + dx[None, :] ** 2)
            radius = torch.log1p(r) / torch.log1p(r.max()).clamp_min(1e-12)
            hit = torch.stack([ky, kx, radius]).to(dtype)
        _GRID_CODE_CACHE[key] = hit
    return hit


class GridPositionalCode(nn.Module):
    """Learned ``Linear(3, width)`` of the fixed grid code: ``[H*W, width]`` per call."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.proj = nn.Linear(GRID_CODE_CHANNELS, width)

    def forward(self, height: int, width: int, like: torch.Tensor) -> torch.Tensor:
        """The code for an ``height x width`` grid, row-major, on ``like``'s device and dtype."""
        planes = grid_coordinate_planes(height, width, like.device, like.dtype)
        return self.proj(planes.flatten(1).transpose(0, 1))


def stamp_attention_arch(module: nn.Module, version: int = ATTENTION_ARCH_VERSION) -> None:
    """Register the version buffer and the hook that refuses a checkpoint of another version.

    ``version`` is per block: a block whose function changes again stamps a higher
    one, so checkpoints of the blocks it did not touch keep loading.
    """
    if version not in _ATTENTION_ARCH_CHANGES:
        raise ValueError(f"unknown attention architecture version {version}")
    module.register_buffer(ATTENTION_ARCH_VERSION_KEY, torch.tensor(version, dtype=torch.long))
    # A host copy: the buffer may sit on the meta device when a checkpoint loads.
    module._attention_arch_expected = version
    module.register_load_state_dict_pre_hook(_refuse_other_version)


def _refuse_other_version(module: nn.Module, state_dict: dict, prefix: str, *args: Any) -> None:
    found = state_dict.get(prefix + ATTENTION_ARCH_VERSION_KEY)
    saved = 1 if found is None else int(found)
    expected = module._attention_arch_expected
    if saved != expected:
        raise ConfigurationError(
            f"{type(module).__name__} checkpoint is attention architecture v{saved}; this "
            f"build is v{expected}. v{expected} {_ATTENTION_ARCH_CHANGES[expected]}, so the "
            "weights compute a different function; retrain the arm."
        )


__all__ = [
    "ATTENTION_ARCH_VERSION",
    "ATTENTION_ARCH_VERSION_KEY",
    "CROSS_CONTRAST_ARCH_VERSION",
    "GRID_CODE_CHANNELS",
    "POSITIONAL_MODES",
    "GridPositionalCode",
    "grid_coordinate_planes",
    "stamp_attention_arch",
    "validate_positional",
]
