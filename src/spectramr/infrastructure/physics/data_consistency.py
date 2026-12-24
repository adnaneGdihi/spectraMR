"""Data Consistency (DC) layers for MRI reconstruction
===================================================

Provides simple DC modules compatible with Cartesian sampling and optional
multi-coil sensitivity maps.
"""

from __future__ import annotations

import logging
from typing import ClassVar

import torch
from torch import nn

from spectramr.core.rank_select import argsort
from spectramr.data.normalization.kspace_log import compress_kspace_log, decompress_kspace_log
from spectramr.infrastructure.physics.dc_mask import align_dc_mask, target_channels
from spectramr.infrastructure.physics.dc_settings import (  # noqa: F401 -- re-exported "no DC" owner
    DISABLED_DC_METHOD,
    DISABLED_DC_SPELLINGS,
    SUPPORTED_NOISE_TYPES,
    canonical_dc_method,
    is_disabled_dc_method,
)

from .fft_ops import _to_complex, fft2c, ifft2c
from .residual_disc import project_residual

logger = logging.getLogger(__name__)

#: Single advertised set of data-consistency methods (SSOT). Both the
#: model-internal DC builder (``KSpaceColdDiffusionGenerator``) and the
#: reverse-diffusion sampler (``PhysicsInformedColdDiffusion``) validate against
#: this one frozenset so a method one accepts, the other can honour. ``hard`` /
#: ``soft`` are closed-form k-space ops; the rest are ``nn.Module`` layers reused
#: from the model at sampling time.
#: Divergence here is what caused the 2026-07-05 ``dc_method='adaptive'`` sampler
#: crash (generator built ``AdaptiveDataConsistency``; sampler knew only hard/soft).
#: ``noise_adaptive`` is a closed-form Wiener/SNR trust layer (``NoiseAdaptiveDataConsistency``)
#: that sets the measurement trust per k-space bin from its measured SNR; ``noise_adjusted``
#: (``NoiseAdjustedDataConsistency``) sets one trust per sample from its noise level.
#: ``whitened_guard`` (``WhitenedGuardDataConsistency``) blends nothing: it clamps each
#: whitened channel of the measured residual to ``guard_radius`` committed-noise sigmas.
VALID_DC_METHODS: frozenset[str] = frozenset(
    {
        "hard",
        "soft",
        "noise_adjusted",
        "adaptive",
        "kan_adaptive",
        "target_aware_fsdc",
        "noise_adaptive",
        "wiener_gain",
        "whitened_guard",
    }
)

#: Methods that enforce off-grid trajectory samples (``nufft_data_consistency``); valid
#: only on a process that ``degrades_off_grid``, where every grid method is refused.
OFF_GRID_DC_METHODS: frozenset[str] = frozenset({"nufft_sample"})


#: A measured coefficient below this fraction of its sample's peak power is
#: zero-padding, not a measurement: exact zeros return from the log1p round trip
#: as ~eps rather than 0.0, and noise power sits far above this ratio.
STRUCTURAL_ZERO_FRACTION = 1e-10


def _require_bool(log_scaled: object, owner: str) -> bool:
    """``log_scaled`` is the arm's ``enable_log_scaling``; guessing it computes the blend
    on the wrong values, so anything but a bool is refused."""
    if not isinstance(log_scaled, bool):
        raise TypeError(f"{owner} needs log_scaled as a bool, got {log_scaled!r}.")
    return log_scaled


def _linear(x: torch.Tensor, log_scaled: bool) -> torch.Tensor:
    """``x`` in linear k-space magnitude, same layout (interleaved or complex)."""
    return decompress_kspace_log(x, channel_dim=1) if log_scaled else x


def _compressed(x: torch.Tensor, log_scaled: bool) -> torch.Tensor:
    """Inverse of :func:`_linear`."""
    return compress_kspace_log(x, channel_dim=1) if log_scaled else x


def _median_to_mean(num_coils: int) -> float:
    """Median over mean of a ``C``-coil average of exponential noise power (Gamma(C, 1/C)).

    ln 2 = 0.693 at C=1; the series is within 1e-3 of the exact median there.
    """
    c = float(max(int(num_coils), 1))
    return 1.0 - 1.0 / (3.0 * c) + 8.0 / (405.0 * c**2) + 184.0 / (25515.0 * c**3)


def _validate_noise_type(noise_type: str, owner: str) -> str:
    """Normalise and validate a ``noise_type``, raising on anything unsupported.

    Three DC layers take this parameter and, before #1525, applied three
    different policies to it: one validated, one stored it unchecked, and one
    accepted it and never stored it at all. One owner, one policy (NN17), and an
    unsupported value RAISES rather than degrading to Gaussian (NN3).

    Args:
        noise_type: The declared noise model.
        owner: Class name, so the message names the layer that rejected it.

    Returns:
        The lower-cased, validated noise type.

    Raises:
        ValueError: If ``noise_type`` is not implemented by any DC layer.
    """
    resolved = str(noise_type).lower()
    if resolved not in SUPPORTED_NOISE_TYPES:
        raise ValueError(
            f"{owner}: unsupported noise_type={noise_type!r}; "
            f"valid values: {sorted(SUPPORTED_NOISE_TYPES)}"
        )
    return resolved


class NoiseSimulatingDataConsistency(nn.Module):
    r"""
    Physics-Informed Data Consistency Layer with Realistic Noise Simulation.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    #: Recorded as a ``post`` stage of the debug snapshot (``snapshot.hooks``).
    snapshot_stage: ClassVar[str] = "post"

    def __init__(
        self,
        train_noise_level: float = 0.01,
        eval_noise_level: float = 0.005,
        noise_type: str = "gaussian",
        noise_lvl: float | None = None,
    ):
        super().__init__()
        if noise_lvl is not None:
            train_noise_level = noise_lvl
            eval_noise_level = noise_lvl

        self.train_noise_level = train_noise_level
        self.eval_noise_level = eval_noise_level
        self.noise_type = _validate_noise_type(noise_type, type(self).__name__)
        self.noise_lvl = noise_lvl

    def forward(self, predicted_img, measured_kspace, mask):
        # 1. Transform estimate to k-space
        if not torch.is_complex(predicted_img) and predicted_img.shape[1] % 2 == 0:
            # Interleaved parsing
            real = predicted_img[:, 0::2, ...]
            imag = predicted_img[:, 1::2, ...]
            x_complex = torch.complex(real, imag)
        elif not torch.is_complex(predicted_img):
            x_complex = _to_complex(predicted_img)
        else:
            x_complex = predicted_img

        kspace_pred = fft2c(x_complex)

        # 2. Enforce Consistency
        if mask.dim() < kspace_pred.dim():
            while mask.dim() < kspace_pred.dim():
                mask = mask.unsqueeze(1)

        if not torch.is_complex(measured_kspace):
            if measured_kspace.shape[1] % 2 == 0:
                real = measured_kspace[:, 0::2, ...]
                imag = measured_kspace[:, 1::2, ...]
                measured_kspace = torch.complex(real, imag)
            else:
                measured_kspace = _to_complex(measured_kspace)

        if torch.is_complex(mask):
            mask = mask.real

        # Ensure mask is float for arithmetic (bool tensors don't support subtraction)
        if mask.dtype == torch.bool:
            mask = mask.float()

        measured_kspace_noisy = self._add_realistic_noise(measured_kspace)
        kspace_consistent = (1 - mask) * kspace_pred + mask * measured_kspace_noisy

        # 3. Return to image space
        image_out = ifft2c(kspace_consistent)

        # Convert back to original format (Interleaved)
        if not torch.is_complex(predicted_img):
            if predicted_img.shape[1] % 2 == 0:
                image_out = torch.stack([image_out.real, image_out.imag], dim=2).flatten(1, 2)
            else:
                image_out = image_out.abs()

        return image_out

    def _add_realistic_noise(self, kspace: torch.Tensor) -> torch.Tensor:
        noise_std = self.train_noise_level if self.training else self.eval_noise_level
        if noise_std == 0.0:
            return kspace
        # noise_type is validated to be 'gaussian' in __init__; no silent fallback.
        return kspace + torch.randn_like(kspace) * noise_std


from .implementations.fft_operator import MultiCoilFFTOperator


class AdaptiveDataConsistency(nn.Module):
    """Adaptive Data Consistency with learnable noise weighting.

    Args:
        log_scaled: Whether the k-space received is ``log1p``-compressed; the blend
            is then computed on linear k-space and the result recompressed, like
            the other blend-based layers.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    #: Recorded as a ``post`` stage of the debug snapshot (``snapshot.hooks``).
    snapshot_stage: ClassVar[str] = "post"

    def __init__(self, log_scaled: bool = False):
        super().__init__()
        self.log_scaled = _require_bool(log_scaled, type(self).__name__)
        self.noise_estimator = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.mc_operator = MultiCoilFFTOperator()

    def forward(
        self,
        img_pred: torch.Tensor,
        measured_kspace: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        sensitivity_maps: torch.Tensor | None = None,
        is_kspace_domain: bool | None = None,
        acs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply adaptive data consistency.

        Supports both image-domain and k-space-domain inputs. When the input
        is already in k-space (``is_kspace_domain=True``), the FFT step is
        skipped to avoid double-FFT corruption.

        Args:
            img_pred: Predicted tensor — image ``[B, C, H, W]`` or k-space
                (interleaved real/imag channels).
            measured_kspace: Acquired k-space measurements.
            mask: Sampling mask ``[B, 1, H, W]``.
            sensitivity_maps: Optional coil sensitivity maps.
            is_kspace_domain: If ``True``, treat *img_pred* as k-space and
                skip the forward FFT.
            acs_mask: Optional ACS-region mask (accepted for API compat,
                currently unused).

        Returns:
            Data-consistent tensor in the same domain as *img_pred*.
        """
        if measured_kspace is None or mask is None:
            return img_pred

        # Auto-detect k-space domain when not explicitly set
        if is_kspace_domain is None:
            is_kspace_domain = (
                not torch.is_complex(img_pred)
                and img_pred.ndim == 4
                and img_pred.shape[1] % 2 == 0
                and measured_kspace is not None
                and not torch.is_complex(measured_kspace)
                and measured_kspace.ndim == 4
                and measured_kspace.shape[1] == img_pred.shape[1]
            )

        if self.log_scaled and not is_kspace_domain:
            raise ValueError(f"{type(self).__name__} with log_scaled=True acts on k-space only.")
        compressed_input = img_pred
        img_pred = _linear(img_pred, self.log_scaled)
        measured_kspace = _linear(measured_kspace, self.log_scaled)
        is_complex_input = torch.is_complex(img_pred)

        # Convert prediction to complex
        if not is_complex_input and img_pred.shape[1] % 2 == 0:
            real = img_pred[:, 0::2, ...]
            imag = img_pred[:, 1::2, ...]
            x = torch.complex(real, imag)
        else:
            x = _to_complex(img_pred)

        # Get k-space prediction: skip FFT if already in k-space domain
        if is_kspace_domain:
            k_pred = x
        elif sensitivity_maps is not None:
            k_pred = self.mc_operator.forward(x, smaps=sensitivity_maps, mask=None)
        else:
            k_pred = fft2c(x)

        # Convert measured k-space to complex
        if not torch.is_complex(measured_kspace):
            real = measured_kspace[:, 0::2, ...]
            imag = measured_kspace[:, 1::2, ...]
            measured_kspace = torch.complex(real, imag)

        # Estimate spatially-varying noise weight from measured data. The mask is
        # aligned against the MEASURED channel count here and against the PREDICTED
        # one below, because a SENSE forward can leave the two different.
        mag = torch.abs(measured_kspace) + 1e-8
        k_mag = torch.log(mag)
        if mask is not None:
            k_mag = k_mag * align_dc_mask(mask, measured_kspace.shape[-3])
        if k_mag.shape[1] > 1:
            k_mag = k_mag.mean(dim=1, keepdim=True)

        lambda_map = self.noise_estimator(k_mag)
        k_new = (1.0 - lambda_map) * k_pred + lambda_map * measured_kspace

        k_out = torch.where(align_dc_mask(mask, k_pred.shape[-3]).bool(), k_new, k_pred)

        # Convert back to output domain
        if is_kspace_domain:
            # Stay in k-space — no IFFT needed
            if not is_complex_input:
                if img_pred.shape[1] % 2 != 0:
                    return k_out.real
                k_out = torch.stack([k_out.real, k_out.imag], dim=2).flatten(1, 2)
            return _compressed(k_out, self.log_scaled).to(compressed_input.dtype)

        # Image-domain output path
        if sensitivity_maps is not None:
            x_out = self.mc_operator.adjoint(k_out, smaps=sensitivity_maps, combine_method="sense")
        else:
            x_out = ifft2c(k_out)

        if is_complex_input:
            return x_out
        elif img_pred.shape[1] % 2 == 0:
            return torch.stack([x_out.real, x_out.imag], dim=2).flatten(1, 2)
        return x_out.real


class SimpleDataConsistency(AdaptiveDataConsistency):
    """Backward compatibility wrapper."""
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    def __init__(
        self,
        weight: float = 1.0,
        method: str = "hard",
        train_noise_level: float = 0.01,
        eval_noise_level: float = 0.005,
        noise_type: str = "gaussian",
        **kwargs,
    ):
        super(AdaptiveDataConsistency, self).__init__()
        self.weight = nn.Parameter(torch.tensor(float(weight)))
        self.method = method
        self.train_noise_level = train_noise_level
        self.eval_noise_level = eval_noise_level
        # Validated rather than merely lower-cased: an unsupported value used to
        # be stored and then ignored by ``_add_realistic_noise``, which is the
        # silent-fallback shape non-negotiable 3 forbids (#1525).
        self.noise_type = _validate_noise_type(noise_type, type(self).__name__)

    def forward(
        self,
        img_pred,
        measured_kspace=None,
        mask=None,
        kspace_obs=None,
        is_kspace_domain=None,
        acs_mask=None,
    ):
        if kspace_obs is not None and measured_kspace is None:
            measured_kspace = kspace_obs
        if measured_kspace is None or mask is None:
            return img_pred

        if is_kspace_domain is None:
            is_kspace_domain = (
                not torch.is_complex(img_pred)
                and img_pred.ndim == 4
                and img_pred.shape[1] % 2 == 0
                and measured_kspace is not None
                and not torch.is_complex(measured_kspace)
                and measured_kspace.ndim == 4
                and measured_kspace.shape[1] == img_pred.shape[1]
            )

        lambda_val = torch.abs(self.weight)

        if is_kspace_domain:
            # K-SPACE Path
            if mask.dim() < img_pred.dim():
                mask = mask.unsqueeze(1)
            mask_num = mask.float()

            k_unsampled = img_pred * (1.0 - mask_num)
            if self.method == "hard":
                # Hard DC: the measurement replaces the prediction exactly at
                # sampled lines (the λ → ∞ limit). ``self.method`` was previously
                # stored but never read, so 'hard' silently produced the soft
                # blend below — an inert knob (CLAUDE.md pitfall #15).
                k_sampled = mask_num * measured_kspace
            else:
                # Soft proximal blend.
                k_sampled = mask_num * (
                    (img_pred + lambda_val * measured_kspace) / (1.0 + lambda_val)
                )
            return k_unsampled + k_sampled

        # IMAGE Path
        if not torch.is_complex(img_pred) and img_pred.shape[1] % 2 == 0:
            real = img_pred[:, 0::2, ...]
            imag = img_pred[:, 1::2, ...]
            x = torch.complex(real, imag)
        else:
            x = _to_complex(img_pred)

        k = fft2c(x)
        if not torch.is_complex(measured_kspace):
            if measured_kspace.shape[1] % 2 == 0:
                real = measured_kspace[:, 0::2, ...]
                imag = measured_kspace[:, 1::2, ...]
                measured_k = torch.complex(real, imag)
            else:
                measured_k = _to_complex(measured_kspace)
        else:
            measured_k = measured_kspace
            if measured_k.ndim == 3:
                measured_k = measured_k.unsqueeze(1)

        measured_k = self._add_realistic_noise(measured_k)

        while mask.dim() < k.dim():
            mask = mask.unsqueeze(1)
        mask_num = mask.float()
        if mask_num.ndim == 4 and mask_num.shape[1] > k.shape[1]:
            mask_num = mask_num[:, : k.shape[1], ...]

        k_unsampled = k * (1.0 - mask_num)
        if self.method == "hard":
            # Hard DC: exact measurement replacement at sampled lines (see the
            # k-space branch above — same inert-knob fix, pitfall #15).
            k_sampled = mask_num * measured_k
        else:
            k_sampled = mask_num * ((k + lambda_val * measured_k) / (1.0 + lambda_val))
        k_out = k_unsampled + k_sampled

        x_out = ifft2c(k_out)
        if torch.is_complex(img_pred):
            return x_out
        elif img_pred.shape[1] % 2 == 0:
            return torch.stack([x_out.real, x_out.imag], dim=2).flatten(1, 2)
        return x_out.real

    def _add_realistic_noise(self, kspace: torch.Tensor) -> torch.Tensor:
        noise_std = self.train_noise_level if self.training else self.eval_noise_level
        if noise_std == 0.0:
            return kspace
        # noise_type is validated to be 'gaussian' in __init__; no silent fallback.
        return kspace + torch.randn_like(kspace) * noise_std


class HardDataConsistency(nn.Module):
    """Hard Data Consistency Layer."""
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    #: Recorded as a ``post`` stage of the debug snapshot (``snapshot.hooks``).
    snapshot_stage: ClassVar[str] = "post"

    def __init__(
        self,
        mask=None,
        kspace_obs=None,
        train_noise_level=0.0,
        eval_noise_level=0.0,
        noise_type="gaussian",
    ):
        """
        Args:
            train_noise_level: Acquisition-noise std added to the measurement
                before it is pinned. **0.0** -- hard DC holds the measurement and
                nothing else, which is the contract its name states and the one
                the reverse loop's ``_apply_observed_dc`` already implemented.
                The previous 0.01/0.005 defaults were reached by four
                no-argument construction sites here, two of them on inference
                paths, so a deployed reconstruction perturbed its own input.
            eval_noise_level: As above. Non-zero at eval also contradicts the
                ``sampler_sigma: 0.0`` determinism every cohort arm declares
                (#1689).
        """
        super().__init__()
        self.register_buffer("mask", mask)
        self.register_buffer("kspace_obs", kspace_obs)
        self.train_noise_level = train_noise_level
        self.eval_noise_level = eval_noise_level
        # ``noise_type`` used to be accepted here and then dropped on the floor:
        # the parameter arrived, was documented, and was never stored, so an
        # unsupported value degraded silently to Gaussian (#1445, #1525,
        # pitfall #9). Validated the way ``NoiseSimulatingDataConsistency`` already does,
        # so the three implementations of this parameter share one policy (NN17).
        self.noise_type = _validate_noise_type(noise_type, type(self).__name__)

    def forward(
        self,
        reconstruction,
        kspace_obs=None,
        mask=None,
        measured_kspace=None,
        is_kspace_domain=None,
        acs_mask=None,
    ):
        """
        Args:
            is_kspace_domain: ``True`` k-space, ``False`` image; ``None`` infers
                k-space from an even real channel count.
        """
        if measured_kspace is not None and kspace_obs is None:
            kspace_obs = measured_kspace
        if kspace_obs is None:
            kspace_obs = self.kspace_obs
        if mask is None:
            mask = self.mask

        kspace_obs = self._add_realistic_noise(kspace_obs)

        if is_kspace_domain is None:
            is_kspace_domain = (
                not torch.is_complex(reconstruction)
                and reconstruction.ndim == 4
                and reconstruction.shape[1] % 2 == 0
            )

        if is_kspace_domain:
            while mask.dim() < reconstruction.dim():
                mask = mask.unsqueeze(1)
            mask_num = self._coefficient_mask(mask, reconstruction)
            kspace_obs = target_channels(kspace_obs, reconstruction.shape[1])

            result = (1.0 - mask_num) * reconstruction + mask_num * kspace_obs
            return result

        # IMAGE Path
        if not torch.is_complex(reconstruction) and reconstruction.shape[1] % 2 == 0:
            real = reconstruction[:, 0::2, ...]
            imag = reconstruction[:, 1::2, ...]
            recon_complex = torch.complex(real, imag)
        else:
            recon_complex = _to_complex(reconstruction)

        k_pred = fft2c(recon_complex)
        if not torch.is_complex(kspace_obs):
            if kspace_obs.shape[1] % 2 == 0:
                real = kspace_obs[:, 0::2, ...]
                imag = kspace_obs[:, 1::2, ...]
                kspace_obs = torch.complex(real, imag)
            else:
                kspace_obs = _to_complex(kspace_obs)

        while mask.dim() < k_pred.dim():
            mask = mask.unsqueeze(1)
        mask_num = align_dc_mask(mask, k_pred.shape[1]).float()
        if kspace_obs.shape[1] > k_pred.shape[1]:
            kspace_obs = kspace_obs[:, : k_pred.shape[1], ...]

        k_fused = (1.0 - mask_num) * k_pred + mask_num * kspace_obs

        img_fused = ifft2c(k_fused)
        if not torch.is_complex(reconstruction):
            if reconstruction.shape[1] % 2 == 0:
                img_fused = torch.stack([img_fused.real, img_fused.imag], dim=2).flatten(1, 2)
            else:
                img_fused = img_fused.abs()
        return img_fused

    @staticmethod
    def _coefficient_mask(mask: torch.Tensor, reconstruction: torch.Tensor) -> torch.Tensor:
        """The mask per complex coefficient, laid out like ``reconstruction``.

        A coefficient is observed as a whole, so an interleaved ``[R0, I0, ...]``
        input gets the same mask on both halves of each coil (``align_dc_mask``).
        """
        if torch.is_complex(reconstruction):
            return align_dc_mask(mask, reconstruction.shape[1]).float()
        channels = reconstruction.shape[1]
        if channels % 2:
            return mask.float()[:, :channels] if mask.shape[1] > channels else mask.float()
        coil_mask = align_dc_mask(mask, channels // 2).float()
        if coil_mask.shape[1] == 1:
            return coil_mask
        return coil_mask.repeat_interleave(2, dim=1)

    def _add_realistic_noise(self, kspace):
        noise_std = self.train_noise_level if self.training else self.eval_noise_level
        if noise_std == 0.0:
            return kspace
        # noise_type is validated to be 'gaussian' in __init__; no silent fallback.
        return kspace + torch.randn_like(kspace) * noise_std


class SoftDataConsistency(nn.Module):
    """Soft Data Consistency Layer."""
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    #: Recorded as a ``post`` stage of the debug snapshot (``snapshot.hooks``).
    snapshot_stage: ClassVar[str] = "post"

    def __init__(
        self, lambda_init: float = 10.0, learnable: bool = True, log_scaled: bool = False
    ):
        """Proximal blend ``(k + lam M y) / (1 + lam M)`` on the sampled bins.

        Args:
            lambda_init: Initial ``lam > 0``. Stored as its softplus pre-image, so the
                gradient never dies at a clamp and ``lam`` cannot reach zero.
            learnable: Whether ``lam`` is optimised.
            log_scaled: Whether the k-space received is ``log1p``-compressed; the blend
                is computed on linear values and the result recompressed.
        """
        super().__init__()
        if float(lambda_init) <= 0.0:
            raise ValueError(f"SoftDataConsistency needs lambda_init > 0, got {lambda_init!r}")
        lam0 = torch.tensor(float(lambda_init), dtype=torch.float64)
        # Inverse softplus, x + log(1 - e^-x): finite for every x > 0, unlike log(expm1(x)).
        raw = (lam0 + torch.log(-torch.expm1(-lam0))).to(torch.get_default_dtype())
        self.lambda_param = nn.Parameter(raw, requires_grad=learnable)
        self.log_scaled = _require_bool(log_scaled, "SoftDataConsistency")

    @property
    def lam(self) -> torch.Tensor:
        """The blend weight ``softplus(lambda_param)``."""
        return torch.nn.functional.softplus(self.lambda_param)

    def forward(
        self,
        predicted_img,
        measured_kspace,
        mask,
        acs_mask=None,
        is_kspace_domain=None,
    ):
        if is_kspace_domain is None:
            is_kspace_domain = (
                not torch.is_complex(predicted_img)
                and predicted_img.ndim == 4
                and predicted_img.shape[1] % 2 == 0
            )

        if self.log_scaled and not is_kspace_domain:
            raise ValueError("SoftDataConsistency with log_scaled=True acts on k-space only.")
        compressed_input = predicted_img
        predicted_img = _linear(predicted_img, self.log_scaled)
        measured_kspace = _linear(measured_kspace, self.log_scaled)
        is_complex_input = torch.is_complex(predicted_img)
        if is_kspace_domain:
            if not is_complex_input:
                real = predicted_img[:, 0::2, ...]
                imag = predicted_img[:, 1::2, ...]
                k_pred = torch.complex(real, imag)
            else:
                k_pred = predicted_img
        else:
            if not is_complex_input and predicted_img.shape[1] % 2 == 0:
                real = predicted_img[:, 0::2, ...]
                imag = predicted_img[:, 1::2, ...]
                x_complex = torch.complex(real, imag)
            else:
                x_complex = _to_complex(predicted_img)
            k_pred = fft2c(x_complex)

        if not torch.is_complex(measured_kspace):
            if measured_kspace.shape[1] % 2 == 0:
                real = measured_kspace[:, 0::2, ...]
                imag = measured_kspace[:, 1::2, ...]
                measured_kspace = torch.complex(real, imag)
            else:
                measured_kspace = _to_complex(measured_kspace)

        while mask.dim() < k_pred.dim():
            mask = mask.unsqueeze(1)
        mask_real = mask.real if torch.is_complex(mask) else mask
        if mask_real.ndim == 4 and mask_real.shape[1] == 2 * k_pred.shape[1]:
            # Real-stacked (R0, I0, R1, I1, ...) like the k-space: coil c is channel 2c.
            mask_real = mask_real[:, 0::2, ...]
        elif mask_real.ndim == 4 and mask_real.shape[1] not in (1, k_pred.shape[1]):
            raise ValueError(
                f"SoftDataConsistency mask has {mask_real.shape[1]} channels for "
                f"{k_pred.shape[1]} complex coils; expected 1, {k_pred.shape[1]} or {2 * k_pred.shape[1]}."
            )

        lam = self.lam
        num = k_pred + lam * measured_kspace * mask_real
        den = 1.0 + lam * mask_real
        k_out = num / den

        if is_kspace_domain:
            if not is_complex_input:
                k_out = torch.stack([k_out.real, k_out.imag], dim=2).flatten(1, 2)
            return _compressed(k_out, self.log_scaled).to(compressed_input.dtype)
        else:
            x_out = ifft2c(k_out)
            if not is_complex_input:
                if predicted_img.shape[1] % 2 == 0:
                    return torch.stack([x_out.real, x_out.imag], dim=2).flatten(1, 2)
                return x_out.abs()
            return x_out


class NoiseAdaptiveDataConsistency(nn.Module):
    r"""Physics-based noise-adaptive data consistency (Wiener / LMMSE trust).

    Blends the network's k-space prediction with the measurement on the sampled
    support using a per-bin Wiener shrinkage weight derived from the measured
    signal-to-noise ratio::

        P(k)   = |y(k)|^2                                    # measured power
        lam(k) = P(k) / (P(k) + softplus(beta) * sigma^2)    # in [0, 1)
        k_new  = (1 - lam) * k_pred + lam * y                # convex blend
        k_out  = where(mask, k_new, k_pred)                  # unsampled = prediction

    High-SNR bins (``P >> sigma^2``, e.g. the k-space centre) get ``lam -> 1`` and
    approach hard DC; noise-dominated bins (``P <~ sigma^2``, the low-field
    periphery) get ``lam -> 0`` and keep the network's denoised prediction. That
    is exactly the low-field denoising behaviour. Unlike the CNN
    ``AdaptiveDataConsistency`` it uses NO learned per-pixel map (only a single
    scalar temperature ``beta``), so it cannot manufacture a measurement-
    independent central blob: ``lam`` is a deterministic function of the *measured*
    magnitude, and unsampled bins are always pure prediction.

    ``sigma^2`` defaults to a self-contained robust estimate: the median power of
    the outermost ``noise_support_frac`` of each sample's *measured* bins, ranked
    by radius, rescaled to the mean noise power (see ``estimate_noise_variance``);
    an explicit ``noise_sigma`` (a
    noise standard deviation, e.g. from M4Raw rep-variance) overrides it.

    Boundedness: ``lam in [0, 1)`` makes ``k_new`` a convex combination of ``y`` and
    ``k_pred``, so ``|k_new| <= max(|y|, |k_pred|)`` per bin (no amplification).

    ``sensitivity_maps`` is accepted for interface parity with the other adaptive
    DC layers but is unused: this closed-form layer is coil-wise (each coil's
    k-space is made consistent independently), which needs no SENSE operator.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    #: Recorded as a ``post`` stage of the debug snapshot (``snapshot.hooks``).
    snapshot_stage: ClassVar[str] = "post"

    def __init__(
        self,
        beta: float = 1.0,
        learnable_beta: bool = False,
        noise_support_frac: float = 0.1,
        eps: float = 1e-8,
        log_scaled: bool = False,
    ) -> None:
        super().__init__()
        self.log_scaled = _require_bool(log_scaled, type(self).__name__)
        if not 0.0 < float(noise_support_frac) <= 1.0:
            raise ValueError(
                f"noise_support_frac must lie in (0, 1], got {noise_support_frac!r}"
            )
        self.beta = nn.Parameter(torch.tensor(float(beta)), requires_grad=bool(learnable_beta))
        self.noise_support_frac = float(noise_support_frac)
        self.eps = float(eps)
        self._coord_cache_shape: tuple[int, int] | None = None
        self.register_buffer("_coord_radius", torch.empty(0), persistent=False)
        # Flat bin indices ordered by radius, outermost first, and its inverse.
        self.register_buffer("_coord_order", torch.empty(0, dtype=torch.long), persistent=False)
        self.register_buffer("_coord_rank", torch.empty(0, dtype=torch.long), persistent=False)
        # Telemetry: [center_mean, periphery_mean, overall_mean, overall_std],
        # populated every forward (parity with KANAdaptiveDataConsistency).
        self.register_buffer("_last_trust_stats", torch.zeros(4), persistent=False)
        # Telemetry: the batch-mean sigma^2 the last trust map was computed against.
        self.register_buffer("_last_sigma2", torch.zeros(()), persistent=False)

    @torch.no_grad()
    def _build_coords(self, H: int, W: int, device) -> None:
        ky = torch.linspace(-(H // 2), H - 1 - H // 2, H, device=device)
        kx = torch.linspace(-(W // 2), W - 1 - W // 2, W, device=device)
        ky_g, kx_g = torch.meshgrid(ky, kx, indexing="ij")
        r = torch.sqrt(ky_g**2 + kx_g**2)
        r_max = float(r.max().item())
        if r_max <= 0:
            r_max = 1.0
        self._coord_radius = r / r_max  # [0, 1]; 0 at the k-space centre
        self._coord_order = argsort(r.flatten(), descending=True)
        self._coord_rank = argsort(self._coord_order)
        self._coord_cache_shape = (H, W)

    @torch.no_grad()
    def noise_region(self, obs: torch.Tensor) -> torch.Tensor:
        """The noise region of the support ``obs``, as a bool map ``[B, 1, H, W]``.

        Per sample, the outermost ``ceil(noise_support_frac * n)`` of its ``n``
        measured bins (``obs > 0``), ranked by radius. ``estimate_noise_variance``
        passes the measured support with structural zeros removed. Ranking the measured support
        rather than thresholding a fixed radius keeps the region non-empty on
        centre-weighted masks (variable-density, gaussian), whose measured bins
        never reach the outer annulus (#2475). Raises when a sample has no
        measured bin, since its noise level is then undefined.
        """
        B, _, H, W = obs.shape
        if self._coord_cache_shape != (H, W):
            self._build_coords(H, W, obs.device)
        measured = (obs > 0).any(dim=1).reshape(B, H * W)
        n = measured.sum(dim=1)
        empty = n == 0
        if obs.is_cuda:
            # An async device assert: the run must stop on an empty support, and a
            # host-side check would sync once per DC call (every reverse step).
            torch._assert_async(~empty.any())
        elif bool(empty.any()):
            raise ValueError(
                "NoiseAdaptiveDataConsistency: sample(s) "
                f"{empty.nonzero().flatten().tolist()} have no measured k-space bin; "
                "the noise variance cannot be estimated from an empty support."
            )
        take = torch.ceil(n.to(torch.float64) * self.noise_support_frac).clamp_min(1)
        ranked = measured[:, self._coord_order]
        keep = ranked & (ranked.cumsum(dim=1) <= take[:, None])
        return keep[:, self._coord_rank].view(B, 1, H, W)

    @torch.no_grad()
    def estimate_noise_variance(
        self,
        power: torch.Tensor,
        obs: torch.Tensor,
        num_coils: int,
        floor: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """Robust per-sample noise power ``sigma^2`` from the outermost measured bins.

        ``power`` is ``[B, 1, H, W]``, the mean over ``num_coils`` coils of ``|y|^2``;
        ``obs`` is the observed support ``[B, 1, H, W]`` (or ``[1, 1, H, W]``, shared).
        Returns ``[B, 1, 1, 1]``: the median of ``power`` over ``noise_region`` of the
        measured support, divided by the median-to-mean ratio of a ``num_coils``-coil
        average of exponential noise power (ln 2 at one coil), so the result is the
        mean noise power ``E|n|^2`` that every consumer subtracts or weighs against.

        Zero-padded coefficients (M4Raw stores 195 of 256 phase-encode lines;
        see ``STRUCTURAL_ZERO_FRACTION``) are left out of the support, or the
        outermost bins would be the padded edge and the estimate would collapse
        to ``eps``.
        """
        B, _, H, W = power.shape
        floor = STRUCTURAL_ZERO_FRACTION * power.amax(dim=(-2, -1), keepdim=True)
        support = (obs.expand(B, -1, H, W) > 0).any(dim=1, keepdim=True) & (power > floor)
        region = self.noise_region(support).reshape(B, H * W)
        # masked_fill takes the NaN as a scalar: a new_tensor here copied host-to-device
        # on every DC call.
        vals = power.reshape(B, H * W).masked_fill(~region, float("nan"))
        median = torch.nanmedian(vals, dim=1).values.view(B, 1, 1, 1)
        return (median / _median_to_mean(num_coils)).clamp_min(self._floor(floor))

    def _floor(self, floor: torch.Tensor | float | None) -> torch.Tensor | float:
        """The power floor of one call: ``eps``, or a caller's per-sample floor."""
        return self.eps if floor is None else floor

    @staticmethod
    def _measured_power(measured_kspace: torch.Tensor) -> torch.Tensor:
        power = measured_kspace.abs() ** 2
        if power.shape[1] > 1:
            power = power.mean(dim=1, keepdim=True)  # share trust across coils
        return power

    def _noise_power(
        self,
        power: torch.Tensor,
        mask: torch.Tensor,
        noise_sigma: torch.Tensor | float | None,
        num_coils: int,
        floor: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """``sigma^2`` as ``[B, 1, 1, 1]``: from ``noise_sigma`` when given, else estimated.

        ``floor`` replaces ``eps`` as the lower bound (a per-sample ``[B, 1, 1, 1]`` power).
        """
        if noise_sigma is None:
            return self.estimate_noise_variance(power, align_dc_mask(mask, 1), num_coils, floor)
        return self._declared_sigma2(noise_sigma, power, floor)

    def _declared_sigma2(
        self,
        noise_sigma: torch.Tensor | float,
        like: torch.Tensor,
        floor: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """A declared ``noise_sigma`` squared, on the device and in the dtype of ``like``."""
        if torch.is_tensor(noise_sigma):
            sigma2 = noise_sigma.to(like) ** 2
            while sigma2.dim() < 4:
                sigma2 = sigma2.unsqueeze(-1)
        else:
            sigma2 = like.new_full((1, 1, 1, 1), float(noise_sigma) ** 2)
        return sigma2.clamp_min(self._floor(floor))

    def _signal_power(self, power: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """The Wiener signal estimate from the measured ``power``: here, each bin's own."""
        del mask
        return power

    def _compute_lambda(
        self,
        power: torch.Tensor,
        sigma2: torch.Tensor,
        plane: tuple[int, ...],
        floor: torch.Tensor | float | None = None,
    ) -> torch.Tensor:
        """The Wiener trust map in ``[0, 1)`` of signal ``power`` against noise ``sigma2``.

        ``power`` may be one value per sample, so the ``(H, W)`` ``plane`` is passed.
        """
        H, W = plane
        if self._coord_cache_shape != (H, W):
            self._build_coords(H, W, power.device)
        beta = torch.nn.functional.softplus(self.beta)
        lam = power / (power + beta * sigma2 + self._floor(floor))

        with torch.no_grad():
            self._last_sigma2.copy_(sigma2.mean().detach())
            r = self._coord_radius
            if r.numel() > 0:
                center = (r < 0.08).float().view(1, 1, H, W)
                periph = 1.0 - center
                lam_c = (lam * center).sum(dim=(-2, -1)) / center.sum().clamp_min(1.0)
                lam_p = (lam * periph).sum(dim=(-2, -1)) / periph.sum().clamp_min(1.0)
                self._last_trust_stats[0] = lam_c.mean().detach()
                self._last_trust_stats[1] = lam_p.mean().detach()
                self._last_trust_stats[2] = lam.mean().detach()
                self._last_trust_stats[3] = lam.std().detach()
        return lam

    def forward(
        self,
        img_pred: torch.Tensor,
        measured_kspace: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        sensitivity_maps: torch.Tensor | None = None,
        is_kspace_domain: bool | None = None,
        acs_mask: torch.Tensor | None = None,
        noise_sigma: torch.Tensor | float | None = None,
        signal_power: torch.Tensor | None = None,
        trust_radius: float | None = None,
    ) -> torch.Tensor:
        """Mirror the ``KANAdaptiveDataConsistency`` interface (see class docstring).

        ``signal_power`` (``[B, 1, H, W]``) replaces ``|y|^2`` as the Wiener
        signal estimate. ``trust_radius`` ``c`` first moves each measured bin of
        the prediction into the disc ``|k_pred - y| <= c * sigma``, so the
        convex blend leaves every measured bin within ``c * sigma`` of ``y``.
        Both default to ``None``, which is the unmodified layer.
        """
        del acs_mask, sensitivity_maps  # coil-wise: no SENSE operator needed
        if measured_kspace is None or mask is None:
            raise ValueError(
                f"{type(self).__name__} needs the measured k-space and its mask; returning the "
                "prediction unblended would skip the declared data consistency."
            )

        if is_kspace_domain is None:
            is_kspace_domain = (
                not torch.is_complex(img_pred)
                and img_pred.ndim == 4
                and img_pred.shape[1] % 2 == 0
                and not torch.is_complex(measured_kspace)
                and measured_kspace.ndim == 4
                and measured_kspace.shape[1] == img_pred.shape[1]
            )

        if self.log_scaled and not is_kspace_domain:
            raise ValueError(f"{type(self).__name__} with log_scaled=True acts on k-space only.")
        compressed_input = img_pred
        img_pred = _linear(img_pred, self.log_scaled)
        measured_kspace = _linear(measured_kspace, self.log_scaled)
        is_complex_input = torch.is_complex(img_pred)
        if not is_complex_input and img_pred.shape[1] % 2 == 0:
            x = torch.complex(img_pred[:, 0::2, ...], img_pred[:, 1::2, ...])
        else:
            x = _to_complex(img_pred)

        k_pred = x if is_kspace_domain else fft2c(x)

        if not torch.is_complex(measured_kspace):
            measured_kspace = torch.complex(
                measured_kspace[:, 0::2, ...], measured_kspace[:, 1::2, ...]
            )

        like = measured_kspace.real
        if noise_sigma is None or signal_power is None:
            power = self._measured_power(measured_kspace)
            sigma2 = self._noise_power(power, mask, noise_sigma, measured_kspace.shape[1])
        else:  # both are given, so the measured power is not needed
            sigma2 = self._declared_sigma2(noise_sigma, like)
        signal = self._signal_power(power, mask) if signal_power is None else signal_power.to(like)
        lambda_map = self._compute_lambda(signal, sigma2, measured_kspace.shape[-2:])
        k_trusted = k_pred
        if trust_radius is not None:
            radius = float(trust_radius) * sigma2.sqrt()
            k_trusted, _ = project_residual(k_pred, measured_kspace, radius, eps=self.eps)
        k_new = (1.0 - lambda_map) * k_trusted + lambda_map * measured_kspace

        k_out = torch.where(align_dc_mask(mask, k_pred.shape[-3]).bool(), k_new, k_pred)

        if is_kspace_domain:
            if not is_complex_input:
                if img_pred.shape[1] % 2 != 0:
                    return k_out.real
                k_out = torch.stack([k_out.real, k_out.imag], dim=2).flatten(1, 2)
            return _compressed(k_out, self.log_scaled).to(compressed_input.dtype)

        x_out = ifft2c(k_out)
        if is_complex_input:
            return x_out
        if img_pred.shape[1] % 2 == 0:
            return torch.stack([x_out.real, x_out.imag], dim=2).flatten(1, 2)
        return x_out.real


class NoiseAdjustedDataConsistency(NoiseAdaptiveDataConsistency):
    r"""Noise-adjusted data consistency: one Wiener trust per sample, set by its noise level.

    The global counterpart of :class:`NoiseAdaptiveDataConsistency`, with the same
    estimator for ``sigma^2`` and the same blend, but the signal power is the sample's
    mean measured power over its acquired support rather than each bin's own::

        P_bar  = mean_{k in support} |y(k)|^2                      # one value per sample
        lam    = P_bar / (P_bar + softplus(beta) * sigma^2)         # in [0, 1)
        k_out  = where(mask, (1 - lam) * k_pred + lam * y, k_pred)

    Every measured bin of a sample is therefore trusted equally, by an amount the
    measurement's noise level sets. Against ``noise_adaptive`` it isolates whether the
    per-bin SNR matters beyond the global noise level; against ``soft`` (one learned
    weight, no noise model) whether the noise level does. Structural zeros are left out
    of the support, as in the noise estimate.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    def forward(
        self,
        img_pred: torch.Tensor,
        measured_kspace: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
        sensitivity_maps: torch.Tensor | None = None,
        is_kspace_domain: bool | None = None,
        acs_mask: torch.Tensor | None = None,
        noise_sigma: torch.Tensor | float | None = None,
        signal_power: torch.Tensor | None = None,
        trust_radius: float | None = None,
    ) -> torch.Tensor:
        """The parent's blend; a caller's ``signal_power`` is refused."""
        if signal_power is not None:
            raise ValueError(
                "NoiseAdjustedDataConsistency sets its own signal power (the sample mean "
                "over the measured support); a caller-supplied signal_power would replace "
                "the method. Use dc_method 'noise_adaptive' for a per-bin signal estimate."
            )
        return super().forward(
            img_pred,
            measured_kspace,
            mask,
            sensitivity_maps=sensitivity_maps,
            is_kspace_domain=is_kspace_domain,
            acs_mask=acs_mask,
            noise_sigma=noise_sigma,
            trust_radius=trust_radius,
        )

    def _signal_power(self, power: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``[B, 1, 1, 1]`` mean of ``power`` over each sample's measured, non-padded bins."""
        b, _, h, w = power.shape
        obs = align_dc_mask(mask, 1).to(power.device).expand(b, -1, h, w) > 0
        floor = STRUCTURAL_ZERO_FRACTION * power.amax(dim=(-2, -1), keepdim=True)
        support = obs & (power > floor)
        total = torch.where(support, power, torch.zeros_like(power)).sum(dim=(-2, -1), keepdim=True)
        count = support.sum(dim=(-2, -1), keepdim=True).clamp_min(1)
        return total / count


def data_consistency(x, k_measured, mask, weight=1.0):
    """Soft (proximal) data-consistency blend of a prediction with measurements.

    Blends at sampled k-space lines as ``(k_pred + weight·k_meas)/(1 + weight)``:
    ``weight=0`` is a pure passthrough (returns the prediction), ``weight→∞``
    approaches hard replacement by the measurement. ``method="soft"`` is passed
    explicitly so ``weight`` is a live knob — the default ``SimpleDataConsistency``
    method is ``"hard"``, which ignores ``weight`` (that would make this helper's
    ``weight`` argument inert, CLAUDE.md pitfall #15).

    Args:
        x: Predicted image (complex) or interleaved real/imag ``[B, 2C, H, W]``.
        k_measured: Measured k-space (complex or interleaved).
        mask: Sampling mask (broadcastable to the k-space shape).
        weight: Soft-DC weight ``λ`` (0 → passthrough, large → hard-like).
    Returns:
        The blended image in the same domain/dtype layout as ``x``.
    """
    dc_layer = SimpleDataConsistency(weight=weight, method="soft")
    return dc_layer(x, k_measured, mask)


class TargetAwareFSDC(nn.Module):
    r"""Target-Aware Frequency-Split Data Consistency (TA-FSDC).

    Physics-informed DC that applies **different consistency strategies** to
    reference vs. target contrast channels, and **frequency-splits** the
    target channel update into low-frequency (ACS) and high-frequency bands.

    In a multi-contrast cold-diffusion pipeline the predicted tensor contains
    both fully-sampled reference contrasts and undersampled target contrasts
    concatenated along the channel axis.  A monolithic DC operator would
    degrade the reference priors and introduce spectral discontinuities on the
    target.  This module avoids both failure modes:

    * **Reference channels**: strict Hard DC — perfectly anchors the
      fully-sampled structural prior manifold that the cross-attention
      module queries.
    * **Target ACS (low-frequency)**: Hard DC — rigorously locks the
      target's macroscopic tissue contrast encoded in the centre of
      k-space (dictated by T₁, T₂, PD relaxometry).
    * **Target HF sampled**: Soft proximal DC — blends the sparse, aliased
      high-frequency target measurements with the coherent structural
      phase synthesised by the network via a learnable weight, stabilising
      the reverse diffusion trajectory.
    * **Target unsampled**: Pure prediction — no measured data exists, so
      the network's cross-contrast synthesis is trusted entirely.

    References
    ----------
    * Ehrhardt et al., "Multicontrast MRI Reconstruction with
      Structure-Guided Total Variation", SIAM J. Imaging Sci. (2015).
    * Chung et al., "Score-based diffusion models for accelerated MRI",
      Med. Image Anal. (2022).
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    #: Recorded as a ``post`` stage of the debug snapshot (``snapshot.hooks``).
    snapshot_stage: ClassVar[str] = "post"

    def __init__(
        self,
        target_channels: int = 8,
        center_fraction: float = 0.03,
        hf_lambda: float = 0.5,
        acs_taper: str | None = None,
        log_scaled: bool = False,
    ):
        """Initialise TA-FSDC.

        Args:
            target_channels: Number of interleaved-real/imag channels that
                belong to the **target** contrast (placed at the *end* of the
                channel dimension).  The remaining leading channels are treated
                as fully-sampled reference contrasts.
            center_fraction: Fraction of k-space height/width that defines the
                Auto-Calibration Signal (ACS) low-frequency band.
            hf_lambda: Initial value for the learnable high-frequency blend
                weight (passed through sigmoid before use).
            acs_taper: Optional apodization for the ACS mask edge. ``None``
                (default) keeps the legacy hard-rectangle window: a binary
                ``2·pad × 2·pad`` box at k-space centre.  The hard rectangle
                has an ``IFFT`` that's a 2-D sinc with strong sidelobes — for
                an under-trained model whose HF prediction is near-zero, the
                ACS-only reconstruction produces a concentrated bright lobe at
                image centre (the "white spot" surfaced by
                ``experiment_130_ti_ccd`` in audit-2026-05-14 §1 round-5).
                Set ``acs_taper="hann"`` to smoothly attenuate the ACS mask
                at its boundary (separable Hann taper over the outer 25% of
                the ACS box's width/height). The resulting ACS window has a
                wider but smoother main lobe in image space — early-training
                renders no longer show a hard saturated central cluster, and
                trained-model behaviour is essentially unchanged (the HF
                prediction dominates outside ACS).
            log_scaled: Whether the k-space received is ``log1p``-compressed; the
                high-frequency blend is computed on linear values.
        """
        super().__init__()
        self.log_scaled = _require_bool(log_scaled, "TargetAwareFSDC")
        self.target_channels = target_channels
        self.center_fraction = center_fraction
        if acs_taper not in (None, "hann"):
            raise ValueError(
                f"TargetAwareFSDC: acs_taper={acs_taper!r} unsupported. "
                "Valid options: None (hard rectangle, legacy) or 'hann' "
                "(separable Hann taper on outer 25% of ACS box). See "
                "audit-2026-05-14 §1 round-5 for the under-training "
                "central-spot rationale."
            )
        self.acs_taper = acs_taper

        # Learnable λ for the high-frequency soft proximal blend.
        # σ(λ_hf) = 0  → trust prediction fully
        # σ(λ_hf) = 1  → trust measurement fully
        self.lambda_hf = nn.Parameter(torch.tensor(float(hf_lambda)))

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _build_acs_mask(self, H: int, W: int, reference: torch.Tensor) -> torch.Tensor:
        """Return a mask selecting the ACS (centre-of-k-space) region.

        Shape: ``[1, 1, H, W]``, same device/dtype as *reference*.

        With ``acs_taper=None`` the mask is binary 0/1 (legacy hard
        rectangle). With ``acs_taper='hann'`` the outer 25% of the box's
        width / height is tapered by a separable Hann window so the IFFT
        of the ACS-only k-space has reduced sidelobes (audit-2026-05-14
        §1 round-5).
        """
        # ``center_fraction`` is the full width of the box, as in fastMRI masks; the
        # pad is its half-width on each side of the centre.
        pad_h = max(1, int(H * self.center_fraction / 2))
        pad_w = max(1, int(W * self.center_fraction / 2))
        ch, cw = H // 2, W // 2

        acs = torch.zeros(1, 1, H, W, device=reference.device, dtype=reference.dtype)

        if self.acs_taper is None:
            acs[:, :, ch - pad_h : ch + pad_h, cw - pad_w : cw + pad_w] = 1.0
            return acs

        # Hann-apodized ACS window: a full-period Hann window spans the
        # ACS box on each axis. The window peaks at 1.0 at the box centre
        # (preserving hard-DC at the macroscopic-contrast core) and rolls
        # smoothly to 0 at the box edges. IFFT-domain effect: vs. the
        # hard rectangle, the IFFT has roughly half the central-peak
        # amplitude and dramatically suppressed sidelobes (Gibbs ringing
        # gone). For an under-trained cold-diffusion model whose HF
        # prediction is near-zero, the central cluster amplitude drops
        # by ~78% (measured on the ``experiment_130_ti_ccd`` fixture)
        # so the renderer's foreground-percentile normalisation no
        # longer saturates a single bright clipped region.
        box_h, box_w = 2 * pad_h, 2 * pad_w
        if box_h < 4 or box_w < 4:
            # ACS too small to taper meaningfully — ``hann_window(2)``
            # returns ``[0, 0]`` (zeros at both endpoints), producing an
            # empty mask. Fall back to the binary rectangle so a tiny
            # ``center_fraction`` still yields a sensible DC anchor.
            acs[:, :, ch - pad_h : ch + pad_h, cw - pad_w : cw + pad_w] = 1.0
            return acs
        prof_h = torch.hann_window(
            box_h,
            periodic=False,
            device=reference.device,
            dtype=reference.dtype,
        )
        prof_w = torch.hann_window(
            box_w,
            periodic=False,
            device=reference.device,
            dtype=reference.dtype,
        )
        win_2d = prof_h.unsqueeze(1) * prof_w.unsqueeze(0)
        acs[:, :, ch - pad_h : ch + pad_h, cw - pad_w : cw + pad_w] = win_2d
        return acs

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        kspace_pred: torch.Tensor,
        kspace_measured: torch.Tensor,
        mask: torch.Tensor,
        is_kspace_domain: bool = True,
        acs_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply Target-Aware Frequency-Split Data Consistency.

        Args:
            kspace_pred: Model-predicted k-space ``[B, C_total, H, W]``
                (interleaved real/imag channels).
            kspace_measured: Acquired k-space measurements.  May be
                ``[B, C_total, H, W]`` (full multi-contrast) or
                ``[B, C_target, H, W]`` (target-only).
            mask: Binary undersampling mask ``[B, 1, H, W]`` (1 = sampled).
            is_kspace_domain: Accepted for API compatibility (TA-FSDC always
                operates in k-space; the flag is ignored).
            acs_mask: Optional external ACS mask.  When ``None`` the ACS region
                is derived from ``center_fraction``.

        Returns:
            Data-consistent k-space ``[B, C_total, H, W]``.
        """
        compressed_dtype = kspace_pred.dtype
        kspace_pred = _linear(kspace_pred, self.log_scaled)
        kspace_measured = _linear(kspace_measured, self.log_scaled)
        B, C_total, H, W = kspace_pred.shape

        # Ensure mask is broadcastable  [B, 1, H, W]
        if mask.dim() < kspace_pred.dim():
            mask = mask.unsqueeze(1)
        # The source/target split slices the channel axis, so a mask holding one
        # channel per interleaved Re/Im half no longer lines up with either side.
        mask_f = align_dc_mask(mask, 1).float()

        # ── 0. Determine reference / target split ────────────────────
        C_target = min(self.target_channels, C_total)
        C_source = C_total - C_target

        source_pred = kspace_pred[:, :C_source, ...]
        target_pred = kspace_pred[:, C_source:, ...]

        # Align kspace_measured to the target region
        C_meas = kspace_measured.shape[1]
        if C_meas >= C_total:
            # Full multi-contrast measurement: split source + target
            source_meas = kspace_measured[:, :C_source, ...]
            target_meas = kspace_measured[:, C_source:, ...]
        elif C_meas >= C_target:
            # Target-only measurement
            source_meas = None
            target_meas = kspace_measured[:, :C_target, ...]
        else:
            # Fewer measured channels than the target region — a wiring/contract
            # violation (predicted k-space needs >= C_target measured channels to
            # apply DC). Silently skipping DC here masks a dropped physics step
            # (CLAUDE.md pitfalls #4/#9/#10), so fail loud instead of degrading.
            raise ValueError(
                f"TA-FSDC: kspace_measured has {C_meas} channels but needs "
                f">= {C_target} target channels; cannot apply data consistency. "
                f"This is a channel-count wiring bug, not a recoverable runtime "
                f"condition."
            )

        # ── 1. Reference channels: strict Hard DC ────────────────────
        # Replace sampled k-space lines with measurements exactly;
        # unsampled regions keep the prediction.
        if C_source > 0 and source_meas is not None:
            source_out = torch.where(mask_f.bool(), source_meas, source_pred)
        else:
            source_out = source_pred

        # ── 2. Target channels: frequency-split DC ───────────────────
        # Build ACS (low-frequency) mask
        if acs_mask is not None:
            lf_mask = acs_mask.float()
        else:
            lf_mask = self._build_acs_mask(H, W, kspace_pred)

        hf_mask = mask_f * (1.0 - lf_mask)  # sampled HF lines
        unsampled_mask = 1.0 - mask_f  # never-acquired lines

        # 2a. ACS region — Hard DC (lock macroscopic tissue contrast)
        target_lf = torch.where(
            lf_mask.bool(),
            target_meas,  # measurement replaces prediction exactly
            target_pred,  # outside ACS → keep prediction
        )

        # 2b. HF sampled — Soft proximal DC (prevent manifold departure)
        blend = torch.sigmoid(self.lambda_hf)
        hf_blend = (1.0 - blend) * target_pred + blend * target_meas

        # 2c. Compose: LF uses hard-replaced values, HF-sampled uses blend,
        #     unsampled keeps pure prediction.
        target_out = lf_mask * target_lf + hf_mask * hf_blend + unsampled_mask * target_pred

        # ── 3. Re-concatenate source + target ────────────────────────
        out = torch.cat([source_out, target_out], dim=1) if C_source > 0 else target_out
        return _compressed(out, self.log_scaled).to(compressed_dtype)


def dc_passthrough_center_patch(
    x_out: torch.Tensor,
    measured_kspace: torch.Tensor | None,
    mask: torch.Tensor | None,
    patch_size: tuple[int, int] | int,
) -> torch.Tensor:
    """Hardcode the central k-space patch of the model output to the measurement.

    The DC bin (and a small region around it) is determined by acquisition,
    not by reconstruction — for any sampled bin in the central low-frequency
    region, the measured value is exact. Routing it around the CNN prevents
    the centre-blob ("white spot") failure mode that dominates iter-0
    visualisations of k-space cold-diffusion variants (see
    docs/validation_image_audit.rst).

    Mathematically identical to the corner case of
    :class:`AdaptiveDataConsistency` with ``lambda_map ≡ 1`` on the centre
    patch; the difference is that this passthrough is deterministic from
    iter 0, whereas AdaptiveDC has to learn the same fact.

    Args:
        x_out: Model output, ``[B, C, H, W]``. May be complex or real-stacked.
        measured_kspace: Measurements, same shape semantics as ``x_out``.
        mask: Sampling mask, broadcastable on the channel and spatial axes.
        patch_size: ``(h, w)`` of the central patch to passthrough. Pass
            ``1`` or ``(1, 1)`` for DC-only.

    Returns:
        ``x_out`` with the centre patch overwritten at sampled bins (mask=1).
        Unsampled bins inside the patch are left as the CNN predicted them.
        No-op if any required argument is ``None``.
    """
    if measured_kspace is None or mask is None:
        return x_out

    H, W = x_out.shape[-2], x_out.shape[-1]
    if isinstance(patch_size, int):
        h, w = patch_size, patch_size
    else:
        h, w = patch_size
    h = max(1, min(int(h), H))
    w = max(1, min(int(w), W))

    # ``fft2c`` uses fftshift, so DC lives at index ``H // 2`` (not
    # ``(H - 1) // 2``). Centre the patch on the DC bin: for h=1 the
    # slice is exactly the DC index; for h=3 it extends one bin to
    # either side.
    cy, cx = H // 2, W // 2
    h_start = max(0, cy - h // 2)
    w_start = max(0, cx - w // 2)
    h_end = min(H, h_start + h)
    w_end = min(W, w_start + w)

    # Channel alignment — for cross-contrast layouts the measurement
    # tensor carries ``[source || target]`` while ``x_out`` is only the
    # target half. Take the LAST C channels to align.
    if measured_kspace.shape[1] > x_out.shape[1]:
        measured_kspace = measured_kspace[:, -x_out.shape[1] :]

    mask_real = mask.real if torch.is_complex(mask) else mask
    if mask_real.dim() >= 2 and mask_real.shape[1] > 1 and mask_real.shape[1] != x_out.shape[1]:
        mask_real = mask_real[:, -x_out.shape[1] :]

    measured_patch = measured_kspace[..., h_start:h_end, w_start:w_end]
    mask_patch = mask_real[..., h_start:h_end, w_start:w_end]
    out_patch = x_out[..., h_start:h_end, w_start:w_end]

    # Batch-dim broadcast for the 5D → 4D slice-flatten case (validation
    # path in ``diffusion.py::validation_step``). When the dataloader emits
    # ``(B, C, H, W, D)`` and the validator flattens to ``(B*D, C, H, W)``,
    # ``x_out`` arrives with batch ``B*D`` while ``mask`` and
    # ``measured_kspace`` were captured pre-flatten at batch ``B``.
    # ``.expand_as(out_patch)`` then fails because expand only handles
    # size-1 dimensions — 2 → 18 is not a singleton expansion. Repeat
    # each batch element ``D`` times to match, which is the same
    # broadcast semantics the IFFT pipeline applies elsewhere.
    # Anchor: experiment_11 cluster run 2026-05-28 19:30 traceback.
    if out_patch.shape[0] != mask_patch.shape[0]:
        if mask_patch.shape[0] > 0 and out_patch.shape[0] % mask_patch.shape[0] == 0:
            n_repeat = out_patch.shape[0] // mask_patch.shape[0]
            mask_patch = mask_patch.repeat_interleave(n_repeat, dim=0)
            if measured_patch.shape[0] == out_patch.shape[0] // n_repeat:
                measured_patch = measured_patch.repeat_interleave(n_repeat, dim=0)
        else:
            # Cannot align batch dims by integer repetition — bail
            # rather than silently corrupt the centre patch.
            return x_out

    # Cast measured to x_out dtype for safe blend (cross-contrast paths
    # can mix complex64 and float32 across the boundary).
    if measured_patch.dtype != out_patch.dtype:
        if torch.is_complex(out_patch) and not torch.is_complex(measured_patch):
            # real-stacked measured → take pairs as complex
            if measured_patch.shape[-3] % 2 == 0:
                measured_patch = torch.complex(
                    measured_patch[..., 0::2, :, :],
                    measured_patch[..., 1::2, :, :],
                )
            else:
                return x_out  # cannot align; bail rather than corrupt
        elif not torch.is_complex(out_patch) and torch.is_complex(measured_patch):
            measured_patch = torch.stack([measured_patch.real, measured_patch.imag], dim=2).flatten(
                1, 2
            )[..., h_start:h_end, w_start:w_end]
        measured_patch = measured_patch.to(out_patch.dtype)

    if mask_patch.shape != out_patch.shape:
        # Broadcast mask to match — repeating along channel if needed.
        mask_patch = mask_patch.expand_as(out_patch)

    new_patch = torch.where(mask_patch.bool(), measured_patch, out_patch)
    x_out_new = x_out.clone()
    x_out_new[..., h_start:h_end, w_start:w_end] = new_patch
    return x_out_new


class ConformalDataConsistency(nn.Module):
    """DC step in conformally-mapped k-space coordinates (§2 of the
    SFC / conformal plan).

    Given a Riemann map ``Φ : Ω → 𝔻`` that takes the non-Cartesian
    sampling region to the unit disk, the forward MRI model becomes

    .. math::
        \\tilde y(z) = M(\\Phi^{-1}(z))\\,(F S x)(\\Phi^{-1}(z)),
        \\quad z\\in\\mathbb{D},

    with the conformal Jacobian ``|Φ'(z)|^2`` absorbed into the
    sampling-density correction. The DC update is

    .. math::
        (\\mathrm{DC}_\\Phi x)(z) = x(z)
        + \\alpha\\,|\\Phi'(z)|^{-1}\\,
        \\bigl(\\tilde y(z) - M(\\Phi^{-1}(z))(F x)(\\Phi^{-1}(z))\\bigr).

    Implementation: caller supplies a pre-computed ``conformal_jacobian``
    tensor (``|Φ'(z)|`` on the canonical polar grid in :math:`\\mathbb{D}`),
    the mapped observation ``y_tilde``, and a sampling mask. The
    operator is a single multiplicative correction — no learnable
    parameters — and is therefore safe to register as a fixed layer
    in any reconstruction strategy.

    References:
        [3] L. V. Ahlfors, *Complex Analysis*, 3rd ed., McGraw-Hill, 1979.
        [4] Driscoll & Trefethen, *Schwarz-Christoffel Mapping*, CUP, 2002.
    """
    IS_PHYSICS_MODULE: ClassVar[bool] = True


    #: Recorded as a ``post`` stage of the debug snapshot (``snapshot.hooks``).
    snapshot_stage: ClassVar[str] = "post"

    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(
        self,
        reconstruction: torch.Tensor,
        *,
        y_tilde: torch.Tensor,
        mask: torch.Tensor,
        conformal_jacobian: torch.Tensor,
    ) -> torch.Tensor:
        """Apply conformal DC.

        Args:
            reconstruction: ``[B, C, H, W]`` current estimate, in the
                conformally-mapped k-space coordinates ``z ∈ 𝔻``.
            y_tilde: Observation in the same coordinates, same shape.
            mask: Binary mask of acquired samples, broadcastable.
            conformal_jacobian: ``|Φ'(z)|`` on the same grid, broadcastable.

        Returns:
            Updated reconstruction.
        """
        inv_jac = conformal_jacobian.clamp_min(1e-6).reciprocal()
        residual = (y_tilde - reconstruction) * mask
        return reconstruction + self.alpha * inv_jac * residual


__all__ = [
    "AdaptiveDataConsistency",
    "ConformalDataConsistency",
    "HardDataConsistency",
    "SimpleDataConsistency",
    "SoftDataConsistency",
    "TargetAwareFSDC",
    "data_consistency",
    "dc_passthrough_center_patch",
]
