"""The one owner of validation-time windowing and chunking for a generator forward.

Training sees patches, validation sees whole volumes or slices. A forward is
therefore windowed to the training crop when the input is larger than it, and
otherwise chunked by ``validation.loader.chunk_size`` so the no-grad peak is
capped. Every strategy's validation forward goes through
:func:`generator_validation_forward`; none windows or chunks on its own.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch

from spectramr.config.schemas.joint_images_rule import joint_images_of
from spectramr.data.plane_spec.patch_plan import declared_patch_size

from .validation_chunking import forward_in_chunks, reconstruction_output


def _spatial_kwargs(forward_kwargs: dict[str, Any], ndim: int) -> list[str]:
    return [k for k, v in forward_kwargs.items() if isinstance(v, torch.Tensor) and v.ndim >= ndim]


def _as_window(patch: Any) -> tuple[int, int, int] | None:
    if not isinstance(patch, (list, tuple)) or len(patch) != 3:
        return None
    return (int(patch[0]), int(patch[1]), int(patch[2]))


def window_3d(
    x: torch.Tensor, patch_size: Any, forward_kwargs: dict[str, Any]
) -> tuple[int, int, int] | None:
    """The training patch, when a 3-D volume is larger than it; None when it fits.

    A volumetric model trained on patches is graded at the shape it trained on:
    a whole volume can exceed memory, or the fixed input shape of the network.
    """
    window = _as_window(patch_size)
    if x.ndim != 5 or window is None:
        return None
    if all(s <= w for s, w in zip(x.shape[2:], window, strict=True)):
        return None
    spatial = _spatial_kwargs(forward_kwargs, 5)
    if spatial:
        raise ValueError(
            f"Validation would window a {tuple(x.shape[2:])} volume into {window} patches, "
            f"but generator inputs {spatial} are whole volumes that cannot be windowed."
        )
    return window


def window_2d(
    x: torch.Tensor, patch_size: Any, forward_kwargs: dict[str, Any]
) -> tuple[int, int] | None:
    """The training crop, when folded slices (N, C, H, W) are larger than it; None when they fit."""
    window = _as_window(patch_size)
    if x.ndim != 4 or window is None or window[2] != 1:
        return None
    window2 = (window[0], window[1])
    if all(s <= w for s, w in zip(x.shape[2:], window2, strict=True)):
        return None
    spatial = _spatial_kwargs(forward_kwargs, 4)
    if spatial:
        raise ValueError(
            f"Validation would window {tuple(x.shape[2:])} slices into {window2} crops, "
            f"but generator inputs {spatial} are whole slices that cannot be windowed."
        )
    return window2


def windowed_forward_3d(
    generator: Callable[..., Any],
    x: torch.Tensor,
    forward_kwargs: dict[str, Any],
    window: tuple[int, int, int],
    per_call: int = 1,
) -> torch.Tensor:
    """Overlapping training-sized patches, Gaussian-weighted back into the volume.

    ``per_call`` windows share a forward: the training batch size, so the no-grad
    call is no larger than a training step's.
    """
    from spectramr.infrastructure.inference.sliding_window import sliding_window_inference

    batch = x.shape[0]

    def predict(patch: torch.Tensor) -> torch.Tensor:
        # Windows are stacked along dim 0, each carrying the whole batch.
        n = patch.shape[0] // batch
        kwargs = {
            k: v.repeat(n, *([1] * (v.ndim - 1)))
            if isinstance(v, torch.Tensor) and v.ndim > 0 and v.shape[0] == batch
            else v
            for k, v in forward_kwargs.items()
        }
        out = reconstruction_output(generator(patch, **kwargs))
        if out.shape[2:] != patch.shape[2:]:
            raise ValueError(
                f"Windowed validation needs an output the shape of its input patch; "
                f"the generator mapped {tuple(patch.shape[2:])} to {tuple(out.shape[2:])}."
            )
        return out

    return sliding_window_inference(
        x, window, predict, sw_batch_size=max(1, per_call // batch), overlap=0.25
    )


def windowed_forward_2d(
    generator: Callable[..., Any],
    x: torch.Tensor,
    forward_kwargs: dict[str, Any],
    window: tuple[int, int],
    chunk: int,
) -> torch.Tensor:
    """Overlapping training-sized crops, Gaussian-weighted back into each slice."""
    from spectramr.infrastructure.inference.sliding_window import sliding_window_inference_2d

    def predict(crop: torch.Tensor) -> torch.Tensor:
        out = forward_in_chunks(
            lambda c, _t, kw: reconstruction_output(generator(c, **kw)),
            crop,
            None,
            forward_kwargs,
            chunk,
        )
        if out.shape[2:] != crop.shape[2:]:
            raise ValueError(
                f"Windowed validation needs an output the shape of its input crop; "
                f"the generator mapped {tuple(crop.shape[2:])} to {tuple(out.shape[2:])}."
            )
        return out

    return sliding_window_inference_2d(x, window, predict, overlap=0.25)


def chunked_forward(
    generator: Callable[..., Any],
    x: torch.Tensor,
    forward_kwargs: dict[str, Any],
    chunk_size: int | None,
) -> Any:
    """The generator on ``x``, split along dim 0 into ``chunk_size`` samples; None means one call."""
    if chunk_size is None or x.shape[0] <= chunk_size:
        return generator(x, **forward_kwargs)
    return forward_in_chunks(
        lambda xc, _t, kw: reconstruction_output(generator(xc, **kw)),
        x,
        None,
        forward_kwargs,
        chunk_size,
    )


def generator_validation_forward(
    generator: Callable[..., Any],
    x: torch.Tensor,
    forward_kwargs: dict[str, Any],
    *,
    patch_size: Sequence[int] | None,
    chunk_size: int | None,
    per_call: int = 1,
) -> Any:
    """The validation forward of a generator: windowed to training, else chunked.

    ``patch_size`` is ``data.sampling.patch_size``; ``chunk_size`` is
    ``validation.loader.chunk_size`` (None when no validation block is declared).
    """
    window = window_3d(x, patch_size, forward_kwargs)
    if window is not None:
        return windowed_forward_3d(generator, x, forward_kwargs, window, per_call)
    window_2d_ = window_2d(x, patch_size, forward_kwargs)
    if window_2d_ is not None:
        chunk = x.shape[0] if chunk_size is None else chunk_size
        return windowed_forward_2d(generator, x, forward_kwargs, window_2d_, chunk)
    return chunked_forward(generator, x, forward_kwargs, chunk_size)


def validation_forward(
    generator: Callable[..., Any],
    x: torch.Tensor,
    config: Any,
    forward_kwargs: dict[str, Any] | None = None,
) -> Any:
    """The validation forward of an arm, sized by its own config.

    Reads ``data.sampling.patch_size``, ``data.loader.batch_size`` and
    ``validation.loader.chunk_size``; a strategy outside ``ModelValidationMixin``
    calls this directly so it does not carry its own copy of the rule.
    """
    data = getattr(config, "data", None)
    patch = declared_patch_size(getattr(data, "sampling", None), "validation windowing")
    loader = getattr(data, "loader", None)
    return generator_validation_forward(
        generator,
        x,
        forward_kwargs or {},
        patch_size=patch,
        chunk_size=chunk_size_of(config),
        per_call=int(getattr(loader, "batch_size", 1) or 1),
    )


def chunk_size_of(config: Any) -> int | None:
    """``validation.loader.chunk_size``; None when the arm declares no validation block.

    A model that joins the images of a scan never sees part of one: its chunk is the next multiple.
    """
    validation = getattr(config, "validation", None)
    if validation is None:
        return None
    size, joint = validation.loader.chunk_size, joint_images_of(getattr(config, "model", None))
    return size if joint is None else -(-size // joint) * joint


def validation_tile_for(x: torch.Tensor, config: Any) -> tuple[int, int] | None:
    """The training crop ``(h, w)`` a 4-D batch is tiled into; None when it fits.

    For strategies that cannot run a whole slice through their own forward (the
    field synthesis and the network both). Tiles are non-overlapping and must
    divide the slice exactly, so :func:`tile_grid` raises otherwise.
    """
    data = getattr(config, "data", None)
    window = _as_window(declared_patch_size(getattr(data, "sampling", None), "validation tiling"))
    if x.ndim != 4 or window is None or window[2] != 1:
        return None
    tile = (window[0], window[1])
    if all(s <= t for s, t in zip(x.shape[2:], tile, strict=True)):
        return None
    return tile


def tile_grid(hw: tuple[int, int], tile: tuple[int, int]) -> tuple[int, int]:
    """The ``(rows, cols)`` of ``tile``s covering ``hw``; raises unless it divides exactly."""
    if hw[0] % tile[0] or hw[1] % tile[1]:
        raise ValueError(
            f"Validation tiles of {tile} need the slice {hw} to be a multiple of the tile; "
            "set the validation sampler to the training patch size."
        )
    return hw[0] // tile[0], hw[1] // tile[1]


def tile_batch(x: torch.Tensor, tile: tuple[int, int]) -> torch.Tensor:
    """``(B, C, H, W)`` -> ``(B*rows*cols, C, th, tw)``; tiles of a sample are contiguous."""
    b, c, h, w = x.shape
    rows, cols = tile_grid((h, w), tile)
    x = x.reshape(b, c, rows, tile[0], cols, tile[1]).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b * rows * cols, c, tile[0], tile[1])


def untile_batch(t: torch.Tensor, batch: int, grid: tuple[int, int]) -> torch.Tensor:
    """Inverse of :func:`tile_batch` for any channel count of the tiled output."""
    rows, cols = grid
    _, c, th, tw = t.shape
    t = t.reshape(batch, rows, cols, c, th, tw).permute(0, 3, 1, 4, 2, 5)
    return t.reshape(batch, c, rows * th, cols * tw)


def padded_extent(size: int, tile: int) -> int:
    """``size`` rounded up to a multiple of ``tile``."""
    return -(-size // tile) * tile


def pad_to(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """Zero-pad a ``(..., H, W)`` tensor at the bottom and right up to ``hw``.

    Zeros are the padding for images, masks and fields alike. A padded tile is only
    ever cropped back off the output (:func:`crop_to`), never graded.
    """
    h, w = x.shape[-2:]
    if (h, w) == tuple(hw):
        return x
    return torch.nn.functional.pad(x, (0, hw[1] - w, 0, hw[0] - h))


def crop_to(x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
    """The top-left ``hw`` of a ``(..., H, W)`` tensor: the slice before padding."""
    return x[..., : hw[0], : hw[1]]


__all__ = [
    "chunk_size_of",
    "crop_to",
    "padded_extent",
    "pad_to",
    "chunked_forward",
    "generator_validation_forward",
    "tile_batch",
    "tile_grid",
    "untile_batch",
    "validation_forward",
    "validation_tile_for",
    "window_2d",
    "window_3d",
    "windowed_forward_2d",
    "windowed_forward_3d",
]
