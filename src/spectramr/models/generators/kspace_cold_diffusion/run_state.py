"""Per-call state stash of the k-space cold-diffusion generator."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager

import torch

from spectramr.models.blocks.kspace_geometry_encoding import (
    as_interleaved_complex,
    kspace_geometry_channels,
)

logger = logging.getLogger(__name__)


def set_current_smaps(self, smaps: torch.Tensor | None) -> None:
    """Stash coil-sensitivity maps so KAN attention blocks can FiLM on them.

    Plan §3.1: KAN attention with ``condition_on_smaps=True`` reads
    from this stash via ``_pull_smaps_from_context()`` rather than
    threading S-maps through every intermediate layer's signature.
    Set automatically at the start of forward() when S-maps are
    present in kwargs; cleared on exit. Tests can also drive this
    directly to exercise the FiLM path with mock data.
    """
    self._current_smaps = smaps
    # Invalidate the pooled-feature cache the attention blocks share
    # (first block to need them recomputes; see
    # ``KANGatedDualDomainAttention._pull_smap_feats_from_context``).
    self._current_smap_feats = None


def set_current_mask(self, mask: torch.Tensor | None) -> None:
    """Stash the acquisition mask; ``forward`` reads it only inside :meth:`mask_scope`.

    The setter alone never conditions a forward: a stash that outlived the call
    that set it would condition a later bare forward on another batch's support.
    """
    self._current_mask = mask


@contextmanager
def mask_scope(self, mask: torch.Tensor | None) -> Iterator[None]:
    """Let a bare ``forward(x, t)`` read ``mask`` for the duration, then restore.

    A reverse sampler or a probe re-enters ``forward`` with no kwargs, so the
    support reaches it out of band; outside a scope a forward without ``mask=``
    gets none. Nested scopes restore the enclosing mask and state on exit.
    """
    prev_mask = getattr(self, "_current_mask", None)
    prev_active = getattr(self, "_mask_scope_active", False)
    self.set_current_mask(mask)
    self._mask_scope_active = True
    try:
        yield
    finally:
        self.set_current_mask(prev_mask)
        self._mask_scope_active = prev_active


def set_current_contrast_idx(self, contrast_idx: torch.Tensor | None) -> None:
    """Stash the contrast id so every reverse step is conditioned on it.

    The third tensor that must survive the reverse loop, for the reason the
    two above it do: ``sample()`` drives ``forward(x_t, t)`` with no kwargs,
    so a contrast id threaded only through the forward signature reaches
    training and nothing else. Without this the cold multistep validation
    path grades an unconditioned model while training conditions every step.
    """
    self._current_contrast_idx = contrast_idx


def set_current_reference(self, reference: torch.Tensor | None) -> None:
    """Stash the source-contrast k-space so every reverse step sees it.

    Same route as the smaps, mask and contrast id: the reverse sampler
    re-enters ``forward(x_t, t)`` with no kwargs.
    """
    self._current_reference = reference


def _geometry_planes(
    self, x: torch.Tensor, support: torch.Tensor | None, acquired: torch.Tensor | None
) -> torch.Tensor | None:
    """``[N, K, H, W]`` geometry planes for the backbone input ``x``, or None.

    ``support`` is the ``mask`` known at this rung: the rung mask in training,
    the current support in the reverse loops. ``acquired`` is the
    scanner-written plane; absent means the acquisition has no line axis and
    every bin is acquirable, the meaning ``measured_lines=None`` has in the
    reverse process.
    """
    if not self.kspace_geometry_channels:
        return None
    if support is None:
        raise ValueError(
            "[KSpaceColdDiffusionGenerator] forward needs mask= (the support known at "
            "this rung): architecture v2 conditions the backbone on it. Training passes "
            "the rung mask and the reverse loops the current support; a bare forward "
            "reads a stashed mask only inside mask_scope() (sample(), the probes). A "
            "caller holding only a zero-filled measurement passes "
            "kspace_geometry_encoding.support_forward_kwargs(model, measurement)."
        )
    n = x.shape[0]
    planes = []
    for plane in (support, acquired):
        if plane is not None and plane.dim() == 4 and plane.shape[0] not in (1, n):
            # A per-volume plane follows the depth flatten onto its slices.
            if n % plane.shape[0]:
                raise ValueError(
                    f"geometry plane batch {plane.shape[0]} does not divide the backbone batch {n}."
                )
            plane = plane.repeat_interleave(n // plane.shape[0], dim=0)
        planes.append(plane)
    return kspace_geometry_channels(
        planes[0],
        planes[1],
        tuple(x.shape[-2:]),
        batch=n,
        line_dim=self._geometry_line_dim,
        dtype=x.real.dtype,
        planes=self.kspace_geometry_planes,
    )


def _geometry_like(planes: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The planes in ``x``'s channel layout: complex channels or (plane, 0) pairs."""
    if torch.is_complex(x):
        return torch.complex(planes, torch.zeros_like(planes))
    return as_interleaved_complex(planes)
