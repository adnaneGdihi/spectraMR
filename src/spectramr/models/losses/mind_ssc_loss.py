"""MIND and MIND-SSC losses for intensity-invariant structure matching.

MIND (Modality Independent Neighbourhood Descriptor) describes each pixel by how
similar its patch is to the patches around it, so two images of the same anatomy at
different contrasts (e.g. ULF vs HF) get similar descriptors. MIND-SSC (self-similarity
context) compares the neighbouring patches with each other instead of with the centre.

References:
    Heinrich et al. "MIND: Modality independent neighbourhood descriptor for multi-modal
    deformable registration." Medical Image Analysis, 2012.
    Heinrich et al. "Towards realtime multimodal fusion for image-guided interventions
    using self-similarities." MICCAI, 2013.
"""

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.losses.registry import register_loss

#: The 2-D four-neighbourhood as (dy, dx), in cyclic order so consecutive entries are
#: the neighbour pairs at distance sqrt(2) that the self-similarity context compares.
_FOUR_NEIGHBOURS: tuple[tuple[int, int], ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))
_EIGHT_NEIGHBOURS: tuple[tuple[int, int], ...] = (
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, -1),
    (0, 1),
    (1, -1),
    (1, 0),
    (1, 1),
)


@register_loss("mind_ssc", domain="image")
class MINDSSCLoss(nn.Module):
    """MIND-SSC loss for anatomical structure preservation.

    **DOMAIN**: IMAGE-SPACE ONLY
    **Input**: [B, C, H, W] image-space intensity
    **3D Support**: No (2-D neighbourhood; a 5-D input raises)

    Args:
        patch_size: Odd side of the Gaussian-weighted patch compared between positions.
        search_radius: Distance in pixels from the centre to each neighbour.
        gaussian_sigma: Sigma of the patch weighting.
        use_self_similarity: ``True`` compares the four neighbours pairwise (MIND-SSC,
            4 features per channel); ``False`` compares the centre with its eight
            neighbours (original MIND, 8 features per channel).

    Mathematical Formulation:
    .. math::

        \\text{MIND}(I, x, r) = \\exp\\left(-\\frac{D_p(I, x, r) - \\min_r D_p}{V(I, x)}\\right),
        \\qquad \\mathcal{L} = \\| \\text{MIND}(\\hat{y}) - \\text{MIND}(y) \\|_2^2

    where :math:`D_p` is the patch distance and :math:`V` its mean over the offsets
    :math:`r`, which makes the descriptor invariant to an affine change of intensity.
    """

    gaussian_kernel: torch.Tensor

    def __init__(
        self,
        patch_size: int = 7,
        search_radius: int = 3,
        gaussian_sigma: float = 1.0,
        use_self_similarity: bool = True,
    ) -> None:
        super().__init__()
        if patch_size < 1 or patch_size % 2 == 0:
            raise ValueError(f"MINDSSCLoss: patch_size must be odd and positive, got {patch_size}")
        if search_radius < 1:
            raise ValueError(f"MINDSSCLoss: search_radius must be >= 1, got {search_radius}")
        self.patch_size = patch_size
        self.search_radius = search_radius
        self.gaussian_sigma = gaussian_sigma
        self.use_self_similarity = use_self_similarity
        self.padding = patch_size // 2

        if use_self_similarity:
            four = _FOUR_NEIGHBOURS
            self.pairs = [(four[i], four[(i + 1) % 4]) for i in range(4)]
        else:
            self.pairs = [((0, 0), offset) for offset in _EIGHT_NEIGHBOURS]
        self.register_buffer(
            "gaussian_kernel",
            self._compute_gaussian_kernel(patch_size, gaussian_sigma).view(
                1, 1, patch_size, patch_size
            ),
            persistent=False,
        )

    def _compute_gaussian_kernel(self, size: int, sigma: float) -> torch.Tensor:
        """Create a normalised 2D Gaussian kernel."""
        coords = torch.arange(size, dtype=torch.float32)
        coords -= size // 2
        g = (-(coords**2) / (2 * sigma**2)).exp()
        kernel = g.unsqueeze(-1) @ g.unsqueeze(0)
        kernel /= kernel.sum()
        return kernel

    def _compute_mind_descriptor(self, img: torch.Tensor) -> torch.Tensor:
        """Compute the descriptor of ``img``.

        Args:
            img: Input image [B, C, H, W]

        Returns:
            Descriptor [B, C*P, H, W] with P = 4 (MIND-SSC) or 8 (MIND), values in (0, 1].
        """
        if img.dim() != 4:
            raise ValueError(f"MINDSSCLoss expects [B, C, H, W], got {tuple(img.shape)}")
        if img.dtype in (torch.float16, torch.bfloat16):
            # exp(-D/V) of squared differences underflows in half precision.
            img = img.float()
        b, c, h, w = img.shape
        r = self.search_radius
        # Replicate padding: a wrap-around shift would compare opposite image edges.
        padded = F.pad(img, (r, r, r, r), mode="replicate")

        def shifted(offset: tuple[int, int]) -> torch.Tensor:
            dy, dx = offset[0] * r, offset[1] * r
            return padded[..., r + dy : r + dy + h, r + dx : r + dx + w]

        # Pair-major stack so one grouped conv applies the patch weighting to all pairs.
        stacked = torch.cat([(shifted(p) - shifted(q)) ** 2 for p, q in self.pairs], dim=1)
        groups = stacked.shape[1]
        gaussian = self.gaussian_kernel.to(device=img.device, dtype=img.dtype)
        distance = F.conv2d(
            F.pad(stacked, (self.padding,) * 4, mode="replicate"),
            gaussian.expand(groups, 1, -1, -1),
            groups=groups,
        ).view(b, len(self.pairs), c, h, w)

        distance = distance - distance.amin(dim=1, keepdim=True)
        variance = distance.mean(dim=1, keepdim=True)
        # Heinrich's bounds on the local variance estimate, relative to its image mean.
        scale = variance.mean(dim=(-2, -1), keepdim=True)
        variance = torch.minimum(torch.maximum(variance, scale * 1e-3), scale * 1e3)
        # The smallest normal number only guards 0/0 on a constant image.
        mind = torch.exp(-distance / (variance + torch.finfo(img.dtype).tiny))
        return mind.transpose(1, 2).reshape(b, c * len(self.pairs), h, w)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        """Mean squared distance between the descriptors of ``pred`` and ``target``.

        Args:
            pred: Predicted image [B, C, H, W]
            target: Target image [B, C, H, W]

        Returns:
            Scalar loss value
        """
        return F.mse_loss(self._compute_mind_descriptor(pred), self._compute_mind_descriptor(target))
