"""K-space and spectrum metrics; the only module here that imports fft2c."""

from typing import Any

import torch

from spectramr.core.metrics.complex_input import as_phase_bearing
from spectramr.core.metrics.evaluation_metrics.base import BaseMetric
from spectramr.core.metrics.registry import register_metric
from spectramr.core.types import Image, Tensor
from spectramr.infrastructure.physics.fft_ops import fft2c


@register_metric("kspace_error", requires_complex=True)
class KSpaceError(BaseMetric):
    r"""Mean absolute k-space error of the complex prediction (lower is better).

    .. math:: \mathrm{mean}\,\lvert \mathbf{F}\hat{x} - \mathbf{F}x \rvert

    Registered ``requires_complex``: the computer hands it the phase-bearing image the
    metric transform held before ``abs()``, and ``fft2c`` transforms it. Under
    ``domain="kspace"`` the inputs already are k-space and are compared as given. The
    magnitude image is refused because its spectrum scores a global phase error as 0.
    """

    def compute_metric(
        self, preds: Image, target: Image, domain: str = "image", **kwargs: Any
    ) -> Tensor:
        """Mean ``|k_pred - k_target|`` over every bin, channel and slice.

        Args:
            preds: Complex prediction, ``[B, 2, H, W]`` real/imag, or under
                ``domain == "kspace"`` an interleaved ``[B, 2C, H, W]`` k-space stack.
            target: Reference, same layout.
            domain: The computer's scoring domain.

        Returns:
            0-d tensor.

        Raises:
            PhaseBlindInputError: An input carries no phase.
        """
        kspace = domain == "kspace"
        pred_c = as_phase_bearing(
            "kspace_error", preds.to(self.device), "prediction", interleaved=kspace
        )
        target_c = as_phase_bearing(
            "kspace_error", target.to(self.device), "target", interleaved=kspace
        )
        if domain != "kspace":
            pred_c = fft2c(pred_c)
            target_c = fft2c(target_c)
        return torch.abs(pred_c - target_c).mean()


def _kspace_pair(
    name: str, preds: Image, target: Image, domain: str, device: Any
) -> tuple[Tensor, Tensor]:
    """The complex spectra ``name`` compares: ``fft2c`` of the image, or k-space as given."""
    kspace = domain == "kspace"
    pred_c = as_phase_bearing(name, preds.to(device), "prediction", interleaved=kspace)
    target_c = as_phase_bearing(name, target.to(device), "target", interleaved=kspace)
    if not kspace:
        pred_c = fft2c(pred_c)
        target_c = fft2c(target_c)
    return pred_c, target_c


def _channels(tensor: Tensor) -> int:
    """Complex channels (coils) of a ``[B, C, H, W]`` tensor; a ``[B, H, W]`` one has one."""
    return int(tensor.shape[1]) if tensor.dim() >= 4 else 1


@register_metric("kspace_error_combined", requires_complex=True)
class KSpaceErrorCombined(BaseMetric):
    r"""Mean absolute error of the coil-combined spectrum (lower is better).

    .. math:: \mathrm{mean}_{k}\,\lvert \mathbf{F}\hat{x} - \mathbf{F}x \rvert

    over every bin of the one combined complex image :math:`x` (the SENSE adjoint
    under ``ifft_sense_adjoint``). A multi-coil input is refused: its mean over coils
    is ``kspace_error_per_coil``, a different quantity.
    """

    def compute_metric(
        self, preds: Image, target: Image, domain: str = "image", **kwargs: Any
    ) -> Tensor:
        """Mean ``|k_pred - k_target|`` over the bins of a single complex channel.

        Raises:
            PhaseBlindInputError: An input carries no phase.
            ValueError: The input has more than one complex channel.
        """
        pred_c, target_c = _kspace_pair("kspace_error_combined", preds, target, domain, self.device)
        if _channels(pred_c) != 1:
            raise ValueError(
                f"kspace_error_combined needs one combined complex image, got "
                f"{_channels(pred_c)} complex channels (per-coil input); declare "
                "kspace_error_per_coil, or combine with ifft_sense_adjoint."
            )
        return torch.abs(pred_c - target_c).mean()


@register_metric("kspace_error_per_coil", requires_complex=True)
class KSpaceErrorPerCoil(BaseMetric):
    r"""Mean over coils of each coil's mean absolute spectrum error (lower is better).

    .. math:: \frac{1}{C}\sum_{c}\mathrm{mean}_{k}\,\lvert \mathbf{F}\hat{x}_c - \mathbf{F}x_c \rvert

    on per-coil complex images (``ifft_magnitude``) or multi-coil k-space (scoring
    domain ``kspace``). Coils share a grid, so this equals the mean over every bin. A
    single complex channel is a combined image and is refused: that is
    ``kspace_error_combined``.
    """

    def compute_metric(
        self, preds: Image, target: Image, domain: str = "image", **kwargs: Any
    ) -> Tensor:
        """Mean ``|k_pred - k_target|`` per coil, averaged over coils.

        Raises:
            PhaseBlindInputError: An input carries no phase.
            ValueError: The input has a single complex channel.
        """
        pred_c, target_c = _kspace_pair("kspace_error_per_coil", preds, target, domain, self.device)
        if _channels(pred_c) < 2:
            raise ValueError(
                "kspace_error_per_coil needs per-coil complex input, got one complex channel "
                "(a combined image); declare kspace_error_combined."
            )
        return torch.abs(pred_c - target_c).mean()


@register_metric("spike_detection")
class SpikeDetection(BaseMetric):
    """Detect K-Space Spikes (Global Z-score > 5)."""

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        # Expects K-Space input logic, but here we likely have image.
        # If image, we convert to K-space
        if not torch.is_complex(preds) and preds.shape[1] != 2:
            kspace = fft2c(preds)
            mag = torch.abs(kspace)
        elif torch.is_complex(preds):
            mag = torch.abs(preds)
        else:
            mag = preds  # Fallback

        mean = mag.mean()
        std = mag.std()

        if std < 1e-9:
            return torch.tensor(0.0, device=self.device)

        z_score = (mag - mean) / std
        max_z = z_score.max()

        if max_z > 5.0:
            return max_z
        return torch.tensor(0.0, device=self.device)


@register_metric("power_spectrum_consistency")
class PowerSpectrumConsistency(BaseMetric):
    """Power Spectrum Consistency Metric.

    Compares radially averaged power spectra between prediction and target.
    This ensures the model generates correct high-frequency texture
    rather than just smooth reconstructions.

    Lower is better (more consistent with target spectrum).
    """

    def __init__(self, num_bins: int = 64, device: str | torch.device = "cpu"):
        super().__init__(device)
        self.num_bins = num_bins

    def radial_profile(self, img: torch.Tensor) -> torch.Tensor:
        """Compute radially averaged power spectrum.

        Args:
            img: [B, C, H, W] image tensor

        Returns:
            [B, num_bins] radial power profile
        """
        B = img.shape[0]
        C = img.shape[1]  # noqa: F841
        H, W = img.shape[-2], img.shape[-1]

        # FFT and power spectrum - use physics module for consistency
        if not torch.is_complex(img):  # noqa: SIM108
            kspace = fft2c(img)  # Already imported from spectramr.infrastructure.physics.fft_ops
        else:
            kspace = img

        power = torch.abs(kspace) ** 2
        power = power.mean(dim=1)  # Average over channels [B, H, W]

        # Create radial coordinate grid
        cy, cx = H // 2, W // 2
        y = torch.arange(H, device=img.device) - cy
        x = torch.arange(W, device=img.device) - cx
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        r = torch.sqrt(xx**2 + yy**2).float()

        # ``fft2c`` already returns centered k-space (DC at H/2, W/2),
        # which matches the ``cy/cx`` of the radial-bin grid above.
        # An extra ``fftshift`` here would un-center ``power`` and
        # misalign the bins — CLAUDE.md pitfall #2. See
        # TODO/backlog_ssot_and_layering_cleanup.md Phase 3.

        # Bin radial distances
        max_r = min(cy, cx)
        bin_edges = torch.linspace(0, max_r, self.num_bins + 1, device=img.device)

        # Bin i holds edge[i] <= r < edge[i+1]; pixels at or past max_r land in a spill bin
        # that is dropped. One scatter replaces the per-bin, per-sample mask loop.
        nb = self.num_bins
        idx = (torch.bucketize(r, bin_edges, right=True) - 1).clamp(max=nb).flatten()
        sums = torch.zeros(B, nb + 1, device=img.device, dtype=power.dtype)
        sums.scatter_add_(1, idx.expand(B, -1), power.reshape(B, -1))
        counts = torch.bincount(idx, minlength=nb + 1).clamp_min(1).to(power.dtype)
        profile = (sums / counts)[:, :nb].float()

        return profile

    def compute_metric(self, preds: Image, target: Image, **kwargs: Any) -> Tensor:
        preds = preds.to(self.device)
        target = target.to(self.device)

        # Compute radial profiles
        pred_profile = self.radial_profile(preds)
        target_profile = self.radial_profile(target)

        # Log-scale comparison (PSC often uses log power)
        pred_log = torch.log(pred_profile + 1e-10)
        target_log = torch.log(target_profile + 1e-10)

        # L1 distance in log-space
        psc = (pred_log - target_log).abs().mean()

        return psc
