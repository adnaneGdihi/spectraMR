"""FFT-based Forward Operator Implementation

This module provides the FFT-based forward operator implementation
that can be registered with the physics operator registry.
"""

import torch

from spectramr.infrastructure.physics.fft_ops import sense_adjoint, sense_forward
from spectramr.infrastructure.physics.registry import BaseForwardOperator, register_operator


def _complex(t: torch.Tensor) -> torch.Tensor:
    """Real -> zero-imaginary complex, channel for channel.

    ``fft_ops._to_complex`` would read an even channel count or a trailing 2 as
    interleaved real/imag; these operators always took a real input as a real image.
    """
    return t if t.is_complex() else t.to(torch.complex64)


def _forward(img: torch.Tensor, smaps: torch.Tensor | None, mask: torch.Tensor | None):
    return sense_forward(_complex(img), None if smaps is None else _complex(smaps), mask)


def _adjoint(
    kspace: torch.Tensor,
    smaps: torch.Tensor | None,
    mask: torch.Tensor | None,
    combine_rss: bool,
) -> torch.Tensor:
    maps = None if smaps is None else _complex(smaps)
    return sense_adjoint(_complex(kspace), maps, mask, combine_rss=combine_rss)


class FFT2DOperator(BaseForwardOperator):
    """2D centred FFT forward operator (``fft2c`` / ``ifft2c``) for MRI reconstruction."""

    def __init__(self, img_size: tuple[int, int] | None = None):
        """Store the nominal image size ``(H, W)``; 256 x 256 when not given."""
        super().__init__()
        self._img_size = img_size or (256, 256)

    def _validate_setup(self) -> None:
        """Validate operator setup."""
        # No special setup required for FFT

    def forward(
        self,
        img: torch.Tensor,
        smaps: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Forward operator: image -> k-space.

        Args:
            img: Real-valued image tensor (B, 1 or C, H, W)
            smaps: Optional complex sensitivity maps (B, C_coils, H, W)
            mask: Optional real-valued sampling mask (B, 1 or C, H, W)
            **kwargs: Additional parameters

        Returns:
            Complex k-space tensor (B, C_coils or C, H, W)

        """
        if img.ndim > 4:
            raise RuntimeError(f"Input image must have at most 4 dimensions, got {img.ndim}")
        return _forward(img, smaps, mask)

    def adjoint(
        self,
        kspace: torch.Tensor,
        smaps: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        combine_rss: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        """Adjoint operator: k-space -> image.

        Args:
            kspace: Complex k-space tensor (B, C_coils or C, H, W)
            smaps: Optional complex sensitivity maps (B, C_coils, H, W)
            mask: Optional real-valued sampling mask (B, 1 or C, H, W)
            combine_rss: If True and smaps provided, return RSS
                combined magnitude
            **kwargs: Additional parameters

        Returns:
            Real or complex image tensor (B, 1 or C, H, W)

        """
        if kspace.ndim > 4:
            raise RuntimeError(f"Input k-space must have at most 4 dimensions, got {kspace.ndim}")
        return _adjoint(kspace, smaps, mask, combine_rss)

    @property
    def img_size(self) -> tuple[int, int]:
        """Get image size (H, W)."""
        return self._img_size

    def get_operator_type(self) -> str:
        """Get string identifier for operator type."""
        return "fft2d"


# Register the operator
register_operator(name="fft2d", operator_class=FFT2DOperator)


class MultiCoilFFTOperator(BaseForwardOperator):
    r"""Multi-coil centred FFT operator with sensitivity map support.

    This operator handles multi-coil MRI data by applying sensitivity maps
    during forward and adjoint operations. It supports both SENSE reconstruction
    and RSS coil combination.
    Mathematical Formulation:
    .. math::

        \mathcal{O}_{MultiCoilFFT}(x) = \mathcal{F}(x \odot S) \odot M"""

    def __init__(self, img_size: tuple[int, int] | None = None):
        """Store the nominal image size ``(H, W)``; 256 x 256 when not given."""
        super().__init__()
        self._img_size = img_size or (256, 256)

    def _validate_setup(self) -> None:
        """Validate operator setup."""
        # No special setup required for multi-coil FFT

    def forward(
        self,
        img: torch.Tensor,
        smaps: torch.Tensor,
        mask: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        """Multi-coil forward operator: image -> k-space.

        Args:
            img: Real-valued image tensor (B, 1, H, W)
            smaps: Complex sensitivity maps (B, num_coils, H, W)
            mask: Optional real-valued sampling mask (B, 1, H, W)
            **kwargs: Additional parameters

        Returns:
            Complex k-space tensor (B, num_coils, H, W)

        """
        if smaps is None:
            raise ValueError("MultiCoilFFTOperator requires sensitivity maps (smaps)")
        return _forward(img, smaps, mask)

    def adjoint(
        self,
        kspace: torch.Tensor,
        smaps: torch.Tensor,
        mask: torch.Tensor | None = None,
        combine_method: str = "sense",
        **kwargs,
    ) -> torch.Tensor:
        """Multi-coil adjoint operator: k-space -> image.

        Args:
            kspace: Complex k-space tensor (B, num_coils, H, W)
            smaps: Complex sensitivity maps (B, num_coils, H, W)
            mask: Optional real-valued sampling mask (B, 1, H, W)
            combine_method: Coil combination method ('sense' or 'rss')
            **kwargs: Additional parameters

        Returns:
            Real-valued image tensor (B, 1, H, W)

        """
        if smaps is None:
            raise ValueError("MultiCoilFFTOperator requires sensitivity maps (smaps)")
        if combine_method not in ("sense", "rss"):
            raise ValueError(f"Unknown combine_method: {combine_method}")
        return _adjoint(kspace, smaps, mask, combine_method == "rss")

    @property
    def img_size(self) -> tuple[int, int]:
        """Get image size (H, W)."""
        return self._img_size

    def get_operator_type(self) -> str:
        """Get string identifier for operator type."""
        return "multi_coil_fft"


# Register the multi-coil operator
register_operator(name="multi_coil_fft", operator_class=MultiCoilFFTOperator)
