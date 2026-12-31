"""k-space series for ``classical_recon``: the loader's axis order, and the temporal basis.

A series whose images are adjacent rows of the batch is regrouped by ``joint_images``.

The ``flow_synthetic`` route serves complex k-space ``[B, C, E, T, H, W]`` (coils, velocity
encodings, frames), its mask ``[B, E, T, H, W]`` and maps ``[B, C, H, W]``. A solver takes the
coils next to the plane and the axis it solves together next to them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch

from spectramr.data.volume_types import channel_stacked_to_complex

__all__ = [
    "BASIS",
    "TemporalBasis",
    "check_joint_images",
    "images_together",
    "is_series",
    "solve_series",
]

#: The solver array the model makes itself, from ``model_kwargs.temporal_basis``.
BASIS = "basis"


def is_series(x: torch.Tensor) -> bool:
    """Whether ``x`` is the ``[B, C, E, T, H, W]`` complex k-space of the frame route."""
    return x.is_complex() and x.ndim == 6


def check_joint_images(meta: Mapping[str, Any], images: int | None) -> int | None:
    """``images`` for a method that solves the images of a series together; raises for any other."""
    if images is None:
        return None
    if isinstance(images, bool) or not isinstance(images, int) or images < 2:
        raise ValueError(f"classical_recon: joint_images must be an int >= 2, got {images!r}.")
    if list(meta["coupled"]) != ["frame"] or meta["output_domain"] != "image" or meta["arrays"]:
        raise ValueError(
            f"classical_recon: joint_images is for a method that solves frames together from their "
            f"k-space alone and returns their images; {meta['name']!r} does not."
        )
    return images


def images_together(
    x: torch.Tensor, mask: torch.Tensor | None, maps: torch.Tensor | None, images: int
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Rows ``[B I, C, H, W]``, ``I`` adjacent images of an item, as ``[B, I, C, H, W]``; the mask as
    ``[B, I, H, W]`` and the maps, the same for all images of an item, as ``[B, 1, C, H, W]``."""
    if x.ndim != 4 or x.shape[0] % images:
        raise ValueError(
            f"classical_recon: joint_images: {images} does not divide the rows of {tuple(x.shape)}."
        )
    x = channel_stacked_to_complex(x.float()) if not x.is_complex() else x
    if mask is not None:
        mask = mask.reshape(-1, images, *mask.shape[-2:])
    return x.unflatten(0, (-1, images)), mask, None if maps is None else maps[::images, None]


def solve_series(
    forward: Callable[..., torch.Tensor],
    x: torch.Tensor,
    mask: torch.Tensor | None,
    maps: torch.Tensor | None,
    *,
    meta: Mapping[str, Any],
) -> torch.Tensor:
    """Complex images ``[B, E, T, H, W]`` of :func:`is_series` k-space.

    An item is one encoding for a method that solves the frames together, one frame for one that
    solves the encodings together, and one image for any other.
    """
    if meta["output_domain"] != "image":
        raise ValueError(
            f"classical_recon: {meta['name']!r} returns {meta['output_domain']}; the k-space "
            "series route scores images only."
        )
    swapped = "velocity_encoding" in meta["coupled"]
    if swapped:
        x, mask = x.transpose(2, 3), None if mask is None else mask.transpose(1, 2)
    together = bool(meta["coupled"])
    batch, _, outer, inner = x.shape[:4]
    lead = 2 if together else 3
    data = x.movedim(1, 3).flatten(0, lead - 1)
    mask = None if mask is None else mask.flatten(0, lead - 1)
    if maps is not None:
        maps = maps.repeat_interleave(outer * (1 if together else inner), dim=0)
        maps = maps.unsqueeze(1) if together else maps
    if not together and mask is not None:
        mask = mask.unsqueeze(1)
    out = channel_stacked_to_complex(forward(data, mask=mask, sensitivity_maps=maps))
    out = out.reshape(batch, outer, inner, *x.shape[-2:])
    return out.transpose(1, 2) if swapped else out


class TemporalBasis:
    """``(T, K)`` orthonormal columns: the ``K`` lowest harmonics of one period of ``T`` frames.

    It is fixed before the scan, so an item's result does not depend on the batch it is in.
    """

    KINDS = ("fourier",)

    def __init__(self, *, kind: str, components: int) -> None:
        if kind not in self.KINDS:
            raise ValueError(
                f"temporal_basis.kind must be one of {list(self.KINDS)}, got {kind!r}."
            )
        if isinstance(components, bool) or not isinstance(components, int) or components < 1:
            raise ValueError(f"temporal_basis.components must be an int >= 1, got {components!r}.")
        if components % 2 == 0:
            raise ValueError(
                f"temporal_basis.components must be odd (0 and pairs of +-h), got {components}."
            )
        self.kind, self.components = kind, components

    @property
    def record(self) -> dict[str, Any]:
        return {"kind": self.kind, "components": self.components}

    def refuse_frames(self, frames: int) -> None:
        """Raise on a series shorter than the basis."""
        if self.components > frames:
            raise ValueError(
                f"temporal_basis.components is {self.components} and the series has {frames} "
                "frames."
            )

    def columns(self, frames: int, device: torch.device) -> torch.Tensor:
        self.refuse_frames(frames)
        time = torch.arange(frames, device=device, dtype=torch.float64)[:, None] / frames
        order = torch.arange(self.components, device=device) - self.components // 2
        phase = 2 * torch.pi * time * order
        return (torch.polar(torch.ones_like(phase), phase) / frames**0.5).to(torch.complex64)

    @classmethod
    def declared(
        cls, spec: Mapping[str, Any] | None, meta: Mapping[str, Any]
    ) -> TemporalBasis | None:
        """The declared basis; raises when the method reads none or needs one."""
        reads = BASIS in meta["arrays"]
        if spec is None and not reads:
            return None
        if spec is None or not reads:
            raise ValueError(
                f"classical_recon: {meta['name']!r} "
                + (
                    "needs model_kwargs.temporal_basis: {kind: fourier, components: K}."
                    if reads
                    else "reads no temporal basis: remove model_kwargs.temporal_basis."
                )
            )
        return cls(**spec)
