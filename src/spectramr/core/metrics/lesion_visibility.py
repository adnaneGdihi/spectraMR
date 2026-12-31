"""How visible a lesion is in each contrast: acute stroke shows on a diffusion image and hardly on
T1, a tumour the other way round. Measured on the noise-free scan, so no table states it."""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["VISIBLE_CNR", "lesion_cnr", "lesion_core", "unseen"]

#: A lesion whose mean differs from its surroundings by less than this many noise standard
#: deviations of one fully sampled pixel counts as not visible in that contrast.
VISIBLE_CNR = 3.0


def lesion_core(lesion: torch.Tensor) -> torch.Tensor:
    """1 on the pixels more than half lesion. A lesion too small to fill one has those covered at
    least half as much as its most covered pixel, whose contrast the tissue around it dilutes."""
    most = lesion.amax()
    return (lesion > torch.where(most > 0.5, 0.5, most / 2)).float()


def lesion_cnr(
    images: torch.Tensor, lesion: torch.Tensor, head: torch.Tensor, noise_std: torch.Tensor
) -> torch.Tensor:
    """Signed ``(lesion - surroundings) / noise`` of ``[N, y, x]`` images; 0 without a lesion.

    ``lesion`` and ``head`` are ``[1, y, x]`` fractions. The surroundings are the tissue two to four
    pixels away, whatever it is: beside the ventricles that includes CSF.
    """

    def grown(pixels: int) -> torch.Tensor:
        return (F.max_pool2d(lesion, 2 * pixels + 1, 1, pixels) > 0).float()

    core = lesion_core(lesion)
    ring = grown(4) * (1 - grown(1)) * (head > 0.99).float()
    n, m = core.sum(), ring.sum()
    inside = (images * core).sum((-2, -1)) / n.clamp_min(1)
    around = (images * ring).sum((-2, -1)) / m.clamp_min(1)
    return (inside - around) / noise_std * ((n > 0) & (m > 0))


def unseen(cnr: torch.Tensor) -> torch.Tensor:
    """Whether no contrast (last axis) shows the lesion."""
    return cnr.abs().amax(-1) < VISIBLE_CNR
