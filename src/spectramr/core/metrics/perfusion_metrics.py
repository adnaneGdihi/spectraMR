"""Perfusion MRI Quality Metrics.

Implements metrics for ASL and DCE-MRI:
- Wash-in / Wash-out Slope
- K-trans / Ve (Tofts model parameters)
- BAT (Bolus Arrival Time)

Follows unit-test.md rules.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from jaxtyping import Float
from torch import Tensor

from spectramr.config.schemas.enums import Regime
from spectramr.core.metrics.registry import register_metric
from spectramr.core.shape_contracts import shape_checked


@register_metric("wash_slope", workflows=frozenset({Regime.PERFUSION}))
class WashSlope(nn.Module):  # type: ignore[misc]
    """Wash-in and Wash-out Slope metrics for DCE-MRI.

    Measures the rate of contrast agent uptake (wash-in) and
    elimination (wash-out) from tissue.
    """

    def __init__(
        self,
        temporal_resolution: float = 1.0,  # seconds per frame
    ) -> None:
        super().__init__()
        self.temporal_resolution = temporal_resolution

    def _find_peak(self, curve: Tensor) -> tuple[int, Tensor]:
        """Find peak enhancement time and value."""
        peak_idx = curve.argmax()
        peak_val = curve[peak_idx]
        return peak_idx.item(), peak_val

    @shape_checked
    def forward(
        self,
        dce_curve: Float[Tensor, "batch voxels time"],
        baseline_frames: int = 5,
    ) -> dict[str, Tensor]:
        """Compute wash-in and wash-out slopes.

        Args:
            dce_curve: Time-intensity curves [B, V, T]
            baseline_frames: Number of pre-contrast frames

        Returns:
            Dictionary with wash_in_slope, wash_out_slope, peak_enhancement

        Returns:
            dict: Dictionary containing tensor outputs.
        """
        B, V, T = dce_curve.shape

        # Baseline
        baseline = dce_curve[:, :, :baseline_frames].mean(dim=-1, keepdim=True)

        # Enhancement curve
        enhancement = dce_curve - baseline

        # Find peak (per voxel)
        peak_vals, peak_times = enhancement.max(dim=-1)

        # Frames from baseline to peak and from peak to the end; a voxel with none has slope 0.
        # The duration is formed in float64 and then cast, as the per-voxel Python product was.
        rise = peak_times - baseline_frames
        fall = (T - 1) - peak_times

        def slope(delta: Tensor, frames: Tensor) -> Tensor:
            # Divide in at least float32: a half-precision divisor rounds 25.9 s to 26.
            wide = torch.promote_types(delta.dtype, torch.float32)
            seconds = (frames.clamp_min(1).double() * self.temporal_resolution).to(wide)
            rate = (delta.to(wide) / seconds).to(delta.dtype)
            return torch.where(frames > 0, rate, torch.zeros_like(delta))

        wash_in = slope(peak_vals, rise)
        wash_out = slope(enhancement[..., -1] - peak_vals, fall)

        return {
            "wash_in_slope": wash_in.mean(),
            "wash_out_slope": wash_out.mean(),
            "peak_enhancement": peak_vals.mean(),
        }


@register_metric("ktrans", workflows=frozenset({Regime.PERFUSION}))
class ToftsModel(nn.Module):  # type: ignore[misc]
    """Extended Tofts Model for DCE-MRI pharmacokinetics.

    Estimates K-trans (transfer constant) and Ve (extracellular volume fraction).

    .. math::

        C_t(t) = K^{trans} \\int_0^t C_p(\tau) e^{-\frac{K^{trans}}{v_e}(t-\tau)} d\tau

    Where:
    - :math:`C_t(t)`: Tissue concentration
    - :math:`C_p(t)`: Plasma concentration (AIF)
    - :math:`K^{trans}`: Volume transfer constant
    - :math:`v_e`: Extracellular volume fraction
    """

    def __init__(
        self,
        temporal_resolution: float = 1.0,
        fit_iterations: int = 100,
    ) -> None:
        super().__init__()
        self.temporal_resolution = temporal_resolution
        self.fit_iterations = fit_iterations

    def _population_aif(
        self,
        t: Tensor,
        dose: float = 0.1,  # mmol/kg
    ) -> Tensor:
        """Parker population-averaged arterial input function.

        AIF(t) = sum of two Gaussians + exponential decay
        """
        # Parker model parameters (simplified)
        A1, A2 = 0.809, 0.330
        T1, T2 = 0.170, 0.365
        sigma1, sigma2 = 0.055, 0.134
        alpha, beta = 1.050, 0.169
        s, tau = 38.078, 0.483

        # Two Gaussian components
        g1 = A1 / (sigma1 * 2.5066) * torch.exp(-0.5 * ((t - T1) / sigma1) ** 2)
        g2 = A2 / (sigma2 * 2.5066) * torch.exp(-0.5 * ((t - T2) / sigma2) ** 2)

        # Exponential modulated sigmoid
        exp_term = alpha * torch.exp(-beta * t) / (1 + torch.exp(-s * (t - tau)))

        aif = dose * (g1 + g2 + exp_term)
        return aif.clamp(min=0.0)

    @shape_checked
    def forward(
        self,
        tissue_curve: Float[Tensor, "batch time"],
        aif: Float[Tensor, "time"] | None = None,  # type: ignore[name-defined]  # noqa: UP037, F821
    ) -> dict[str, Tensor]:
        """Fit Tofts model to tissue curve.

        Args:
            tissue_curve: Tissue concentration curve
            aif: Arterial input function (uses population AIF if None)

        Returns:
            Dictionary with Ktrans, Ve, Kep, and fit quality

        Returns:
            dict: Dictionary containing tensor outputs.
        """
        B, T = tissue_curve.shape
        device = tissue_curve.device

        # Time axis
        t = torch.arange(T, device=device).float() * self.temporal_resolution

        # AIF
        if aif is None:
            aif = self._population_aif(t)

        # Grid search for Ktrans and Ve (simplified fitting)
        ktrans_range = torch.linspace(0.01, 1.0, 20, device=device)
        ve_range = torch.linspace(0.05, 0.8, 20, device=device)

        best_ktrans = torch.zeros(B, device=device)
        best_ve = torch.zeros(B, device=device)
        best_error = torch.full((B,), float("inf"), device=device)

        for kt in ktrans_range:
            for ve in ve_range:
                kep = kt / ve

                # Convolution: Ct(t) = Ktrans * (Cp * exp(-kep*t))
                kernel = kt * torch.exp(-kep * t)
                ct_pred = (
                    torch.nn.functional.conv1d(
                        aif.unsqueeze(0).unsqueeze(0),
                        kernel.flip(0).unsqueeze(0).unsqueeze(0),
                        padding=T - 1,
                    )[:, :, :T].squeeze()
                    * self.temporal_resolution
                )

                # Fit error
                error = ((tissue_curve - ct_pred.unsqueeze(0)) ** 2).mean(dim=1)

                # Update best
                improved = error < best_error
                best_ktrans[improved] = kt
                best_ve[improved] = ve
                best_error[improved] = error[improved]

        return {
            "Ktrans": best_ktrans.mean(),
            "Ve": best_ve.mean(),
            "Kep": (best_ktrans / best_ve).mean(),
            "fit_error": best_error.mean(),
        }


@register_metric("bat", workflows=frozenset({Regime.PERFUSION}))
class BAT(nn.Module):  # type: ignore[misc]
    """Bolus Arrival Time (BAT) estimation.

    Detects when contrast agent first arrives at tissue.
    """

    def __init__(
        self,
        threshold_factor: float = 2.0,  # Multiples of baseline std
    ) -> None:
        super().__init__()
        self.threshold_factor = threshold_factor

    @shape_checked
    def forward(
        self,
        dce_curve: Float[Tensor, "batch time"],
        baseline_frames: int = 5,
        temporal_resolution: float = 1.0,
    ) -> Float[Tensor, "batch"]:  # type: ignore[name-defined]  # noqa: UP037, F821
        """Estimate bolus arrival time.

        Args:
            dce_curve: Time-intensity curve
            baseline_frames: Pre-contrast frames
            temporal_resolution: Seconds per frame

        Returns:
            BAT in seconds for each curve
        """
        B, T = dce_curve.shape
        device = dce_curve.device

        # Baseline statistics
        baseline = dce_curve[:, :baseline_frames]
        baseline_mean = baseline.mean(dim=1, keepdim=True)
        baseline_std = baseline.std(dim=1, keepdim=True)

        # Threshold
        threshold = baseline_mean + self.threshold_factor * baseline_std

        # Find first crossing
        above_threshold = dce_curve > threshold

        bat = torch.zeros(B, device=device)
        for b in range(B):
            crossings = torch.where(above_threshold[b])[0]
            if len(crossings) > 0:
                bat[b] = crossings[0].float() * temporal_resolution
            else:
                bat[b] = T * temporal_resolution  # No arrival detected

        return bat


# requires_reference=False: a count of negative voxels in ONE perfusion map is a
# no-reference quality measure -- ``forward`` takes no target. The registry default
# is True, so the undeclared contract produced a TypeError for any caller that
# trusted it (#607).
@register_metric(
    "negative_voxels",
    requires_reference=False,
    workflows=frozenset({Regime.PERFUSION}),
)
class NegativeVoxelCount(nn.Module):  # type: ignore[misc]
    """Count of negative voxels in perfusion maps.

    Negative values in CBF/CBV maps indicate fitting errors or artifacts.
    """

    @shape_checked
    def forward(
        self,
        perfusion_map: Float[Tensor, "batch channels height width"],
    ) -> Float[Tensor, ""]:
        """Count percentage of negative voxels.

        Returns:
            Percentage of negative voxels (lower is better)
        """
        negative_count = (perfusion_map < 0).float().sum()
        total_count = perfusion_map.numel()

        return (negative_count / total_count) * 100.0


@register_metric("cbf_rmse", workflows=frozenset({Regime.PERFUSION}))
class CBFRMSE(nn.Module):  # type: ignore[misc]
    """RMSE of cerebral blood flow maps (ASL / DSC), lower is better."""

    def forward(self, cbf_pred: Tensor, cbf_target: Tensor) -> Tensor:
        """Root-mean-square error between predicted and reference CBF maps."""
        return torch.sqrt(torch.mean((cbf_pred - cbf_target) ** 2))


@register_metric("att_mae", workflows=frozenset({Regime.PERFUSION}))
class ATTMae(nn.Module):  # type: ignore[misc]
    """Mean-absolute error of arterial transit time (ASL), lower is better."""

    def forward(self, att_pred: Tensor, att_target: Tensor) -> Tensor:
        """Mean absolute error between predicted and reference ATT maps."""
        return (att_pred - att_target).abs().mean()
