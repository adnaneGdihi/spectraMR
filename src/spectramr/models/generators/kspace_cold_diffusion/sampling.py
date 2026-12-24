"""Generation and sampling of the k-space cold-diffusion generator."""

import logging

import torch

from spectramr.infrastructure.physics.fft_ops import sense_adjoint
from spectramr.models.diffusion.kspace_process import paired_complex
from spectramr.models.diffusion.reverse_domain import linear_kspace
from spectramr.models.generators.kspace_cold_diffusion import sampling_loop

logger = logging.getLogger(__name__)


def generate(
    self,
    x: torch.Tensor,
    timestep: torch.Tensor | int | None = None,  # ignored in full loop
    output_domain: str = "image",
    **kwargs,
) -> torch.Tensor:
    """Reconstruct with the reverse loop, then read the result out.

    ``output_domain="kspace"`` returns the sampler's k-space unchanged. Otherwise the
    ``[B, 1, H, W]`` magnitude image is formed in linear k-space: SENSE-combined when
    ``smaps`` / ``sensitivity_maps`` is given, the plain inverse FFT for one coil. A keyword
    :meth:`sample` reads (``start_timestep``, ``measured_lines``, ...) is passed on to it.

    Raises:
        ValueError: Several coils and no maps to combine them.
    """
    measurement = kwargs.pop("measurement", x)
    maps = kwargs.get("smaps")
    if maps is None:
        maps = kwargs.get("sensitivity_maps")
    coils = measurement.shape[1] // (1 if torch.is_complex(measurement) else 2)
    if output_domain != "kspace" and maps is None and coils > 1:
        raise ValueError(
            f"generate() got {coils} coils and no sensitivity_maps to combine them. "
            "Pass the maps, or output_domain='kspace'."
        )
    kspace_pred = self.sample(measurement=measurement, device=x.device, **kwargs)
    if output_domain == "kspace":
        return kspace_pred

    k = linear_kspace(kspace_pred, log_scaled=bool(self._kspace_log_scaled))
    return sense_adjoint(k, None if maps is None else paired_complex(maps)).abs()


def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
    return (input_shape[0], input_shape[2], input_shape[3])


def get_parameter_count(self) -> int:
    return sum(p.numel() for p in self.parameters())


def sample(
    self,
    measurement: torch.Tensor,
    mask: torch.Tensor | None = None,
    device: torch.device | None = None,
    inference_timesteps: int | None = None,
    start_timestep: int | None = None,
    seed_offset: int = 0,
    **kwargs,  # Accept additional args like 'time' from caller
) -> torch.Tensor:
    """Inference: reconstruct from highly accelerated measurement.

    Args:
        measurement: The input undersampled k-space (x_T)
        mask: Measurement mask. Omitted, it is the forward process's cascade mask at
            ``start_timestep``; a process without one, or a measurement carrying
            data outside it, raises (#2555).
        device: Device to run on
        inference_timesteps: Number of inference steps (default: use training timesteps)
            Set to smaller value (e.g. 50) for faster inference
        start_timestep: Timestep the measurement is degraded AT — the head of
            the reverse trajectory. ``None`` starts fully degraded
            (``num_timesteps - 1``), which is only correct when the input is at
            MAX acceleration. Forwarded only to samplers whose ``sample()``
            accepts it; for the others a warning is logged rather than the
            argument being dropped in silence (pitfall #15).
        seed_offset: Ensemble member index for a multi-sample validation
            (``validation.sampling.ensemble_samples``): the resolved sampler
            seeds member ``i``'s noise stream with ``sampler_seed + i``.
            Forwarded only when the sampler's ``sample()`` declares it, and a
            NON-ZERO offset the sampler cannot take RAISES rather than warns:
            a member that replays member 0's stream makes the ensemble a
            facade, which is worse than a missing head (non-negotiable 16).
        **kwargs: ``smaps`` / ``sensitivity_maps`` (image-domain, complex or
            real-interleaved) are stashed for the duration of the reverse
            loop so ``forward()`` can condition EVERY step on them. Omit
            them on an arm with ``expects_smaps_concat`` and the backbone
            raises on the first step rather than silently reconstructing
            through an untrained projection (#1326).

    Returns:
        Reconstructed fully-sampled k-space
    """
    _smaps_arg = kwargs.pop("smaps", None)
    if _smaps_arg is None:
        _smaps_arg = kwargs.pop("sensitivity_maps", None)
    _contrast_arg = kwargs.pop("contrast_idx", None)
    _reference_arg = kwargs.pop("reference", None)
    _measured_lines = kwargs.pop("measured_lines", None)
    _noise_sigma = kwargs.pop("measurement_noise_sigma", None)
    # Ensure 4D shape if 5D with singleton depth (consistency with forward)
    while measurement.dim() > 5 or (measurement.dim() == 5 and measurement.shape[-1] == 1):
        if measurement.shape[-1] == 1:
            measurement = measurement.squeeze(-1)
        else:
            break

    # Also ensure mask matches measurement shape
    if mask is not None:
        while mask.dim() > 5 or (mask.dim() == 5 and mask.shape[-1] == 1):
            if mask.shape[-1] == 1:
                mask = mask.squeeze(-1)
            else:
                break

    if device is None:
        device = measurement.device

    self.eval()
    with torch.no_grad():
        return sampling_loop.reverse_loop(
            self,
            measurement,
            mask,
            inference_timesteps,
            start_timestep,
            seed_offset,
            _contrast_arg,
            _measured_lines,
            _noise_sigma,
            _reference_arg,
            _smaps_arg,
        )
