r"""Score-MRI (Chung and Ye, MedIA 2022) in the k-space seat of the cold-diffusion bridge.

An unconditional VE-SDE score prior on the SENSE-combined image is sampled from the rung
measurement :math:`y = M F S x` by the registered ``pc_sampler_consistency`` sampler with a
SENSE Landweber step after every update, and the solution returns as multi-coil k-space,

.. math::

    \hat k = F S \hat x, \qquad \hat x \sim p(x \mid y), \qquad
    s_\theta(x, t) = \frac{D_\theta(x, t) - x}{\sigma(t)^2}.

The network is trained separately by denoising score matching through
``ScoreSDEEngine`` in rung-scored mode, and this backbone samples under ``no_grad`` only. The
generator's hard DC then pins the measured bins, since the Landweber step is not a projection.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.data.normalization.kspace_log import compress_kspace_log, decompress_kspace_log
from spectramr.infrastructure.physics.multicoil_ei_operator import MulticoilEIOperator
from spectramr.models.blocks.attention_domains import complex_to_interleaved, interleaved_to_complex
from spectramr.models.diffusion.samplers import get_sampler
from spectramr.models.diffusion.samplers.pc_sampler_consistency import SAMPLING_EPS
from spectramr.models.diffusion.score_sde.sde import VESDE
from spectramr.models.diffusion.score_sde.ve_parameterization import (
    SCORE_MRI_TIME_SCALE,
    ve_denoise,
    ve_score,
)
from spectramr.models.generators.backbone_capabilities import is_finite_positive, is_int_at_least
from spectramr.models.generators.e2e_varnet_backbone import (
    complex_coil_maps,
    physics_precision,
    support_plane,
)
from spectramr.models.generators.kwarg_namespace import keys_with_prefix
from spectramr.models.interfaces.models import IGenerator
from spectramr.models.registry import get_model_class

__all__ = ["SCORE_MRI_KNOBS", "SCORE_NETWORK_MODEL", "ScoreMRIBackbone", "score_mri_knob_defects"]

#: The model-registry name of the score network (the time-conditioned reconstruction U-Net).
SCORE_NETWORK_MODEL = "configurable_unet"
#: The denoiser form (``ve_parameterization.VE_FORMS``): noise prediction with a skip.
VE_FORM = "noise_skip"
_WHERE = "at the score_mri backbone"


def _is_channel_mult(value: Any) -> bool:
    # One entry per U-Net level; the network needs at least one down/up step.
    return (
        isinstance(value, (list, tuple))
        and len(value) >= 2
        and all(is_int_at_least(1)(m) for m in value)
    )


#: Every ``score_mri_*`` knob, its legal values and its test. All are required.
_RULES: dict[str, tuple[str, Any]] = {
    "score_mri_sigma_min": ("a finite number > 0", is_finite_positive),
    "score_mri_sigma_max": ("a finite number > score_mri_sigma_min", is_finite_positive),
    "score_mri_num_steps": ("an integer >= 1", is_int_at_least(1)),
    "score_mri_snr": ("a finite number > 0", is_finite_positive),
    "score_mri_corrector_steps": ("an integer >= 0", is_int_at_least(0)),
    "score_mri_dc_weight": ("a number in (0, 1] (physics.data_consistency.weight)", lambda v: is_finite_positive(v) and v <= 1),
    "score_mri_seed": ("an integer >= 0", is_int_at_least(0)),
    "score_mri_channel_mult": ("a list of two or more integers >= 1", _is_channel_mult),
}
SCORE_MRI_KNOBS: tuple[str, ...] = tuple(_RULES)


def score_mri_knob_defects(kw: Mapping[str, Any]) -> list[str]:
    """Missing, unknown or illegal ``score_mri_*`` knobs; nothing has a default."""
    defects = [
        f"model_kwargs.{key} is not a knob of backbone_type: score_mri; it reads "
        f"{list(SCORE_MRI_KNOBS)}."
        for key in keys_with_prefix(kw, "score_mri_")
        if key not in _RULES
    ]
    for key, (legal, accepts) in _RULES.items():
        value = kw.get(key)
        if value is None:
            defects.append(f"model_kwargs.{key} is required by backbone_type: score_mri ({legal}).")
        elif not accepts(value):
            defects.append(f"model_kwargs.{key} must be {legal}, got {value!r}.")
    low, high = kw.get("score_mri_sigma_min"), kw.get("score_mri_sigma_max")
    if is_finite_positive(low) and is_finite_positive(high) and not high > low:
        defects.append(
            f"model_kwargs.score_mri_sigma_max={high!r} must exceed score_mri_sigma_min={low!r}."
        )
    return defects


class ScoreMRIBackbone(nn.Module, IGenerator):
    """A VE-SDE score prior sampled by PC with SENSE data consistency; k-space in and out.

    Args:
        out_channels: real channels of the predicted coil field (two per coil); the leading
            ``out_channels`` input channels are the measured field.
        kspace_log_scaled: whether that field is ``log1p``-compressed in magnitude.
        width: the network's first-level width (``model_kwargs.base_channels``).
        time_dim: the network's time-embedding width (``model_kwargs.time_embedding_dim``).
        knobs: every ``score_mri_*`` knob (:data:`SCORE_MRI_KNOBS`).
        network: a score network ``net(x, t)`` to use instead of building one (tests).

    Raises:
        ValueError: on any defect :func:`score_mri_knob_defects` reports.
    """

    #: No pre-DC readout: a t=0 probe would run one more full PC chain the paper never scores.
    exposes_pre_dc: ClassVar[bool] = False

    def __init__(
        self,
        out_channels: int,
        *,
        kspace_log_scaled: bool | None,
        width: int,
        time_dim: int,
        knobs: Mapping[str, Any],
        network: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if out_channels < 2 or out_channels % 2:
            raise ValueError(
                f"backbone_type=score_mri predicts complex coils: out_channels must be even, "
                f"got {out_channels}."
            )
        if kspace_log_scaled is None:
            raise ValueError(
                "backbone_type=score_mri samples in linear k-space and was not told whether "
                "its input is log1p-compressed; pass kspace_log_scaled."
            )
        defects = score_mri_knob_defects(knobs)
        if defects:
            raise ValueError("backbone_type=score_mri: " + " ".join(defects))
        self.out_channels = int(out_channels)
        self.kspace_log_scaled = bool(kspace_log_scaled)
        self.sigma_min = float(knobs["score_mri_sigma_min"])
        self.sigma_max = float(knobs["score_mri_sigma_max"])
        self.num_steps = int(knobs["score_mri_num_steps"])
        self.snr = float(knobs["score_mri_snr"])
        self.corrector_steps = int(knobs["score_mri_corrector_steps"])
        self.dc_weight = float(knobs["score_mri_dc_weight"])
        self.seed = int(knobs["score_mri_seed"])
        self.channel_mult = tuple(int(m) for m in knobs["score_mri_channel_mult"])
        self.width = int(width)
        self.time_dim = int(time_dim)
        self.sde = VESDE(self.sigma_min, self.sigma_max, N=self.num_steps)
        self.net = network if network is not None else self._build_network()

    def _build_network(self) -> nn.Module:
        import spectramr.models.reconstruction.unet  # noqa: F401  registers configurable_unet

        return get_model_class(SCORE_NETWORK_MODEL)(
            in_channels=2,
            out_channels=2,
            model_channels=self.width,
            channel_mult=self.channel_mult,
            time_dim=self.time_dim,
            use_attention=False,
            time_embedding_type="sinusoidal",
        )

    def denoise(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """The Tweedie denoiser ``D(x_t, t)`` on a ``[B, 2, H, W]`` image, ``t`` in ``(0, 1]``."""
        return ve_denoise(self.net, self.sde, x_t, t, SCORE_MRI_TIME_SCALE, form=VE_FORM)

    def clean_image(self, kspace: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
        """``S^H F^H k`` of a (compressed) interleaved coil field: the image the prior models."""
        with physics_precision(kspace.device):
            field = self._linear(kspace[:, : self.out_channels].float())
            coils = complex_coil_maps(maps, field.shape[1] // 2, backbone="score_mri")
            return MulticoilEIOperator(coils, None, where=_WHERE).combine(field)

    def _linear(self, field: torch.Tensor) -> torch.Tensor:
        return decompress_kspace_log(field, channel_dim=1) if self.kspace_log_scaled else field

    @property
    def mechanism_record(self) -> dict[str, Any]:
        """Every resolved knob, the network, the sampler and the declared paper deviations."""
        return {
            "backbone": "score_mri",
            "score_mri_sigma_min": self.sigma_min,
            "score_mri_sigma_max": self.sigma_max,
            "score_mri_num_steps": self.num_steps,
            "score_mri_snr": self.snr,
            "score_mri_corrector_steps": self.corrector_steps,
            "score_mri_dc_weight": self.dc_weight,
            "score_mri_seed": self.seed,
            "score_mri_channel_mult": list(self.channel_mult),
            "network": type(self.net).__name__,
            "network_width": self.width,
            "network_time_dim": self.time_dim,
            "sde": "vesde",
            "parameterization": (
                f"{VE_FORM}: D = x_t - sigma * net(x_t / sqrt(1 + sigma^2), t * "
                f"{SCORE_MRI_TIME_SCALE}); score = -net / sigma"
            ),
            "time_conditioning": f"t * {SCORE_MRI_TIME_SCALE}",
            "sampling_eps": SAMPLING_EPS,
            "sampler": "pc_sampler_consistency, corrector then predictor at each level",
            "consistency": "sense_complex: x += (w / L) A^H (y - A x), L per sample",
            "langevin_step": "per-sample score and noise norms",
            "seeding": "torch.Generator(device).manual_seed(score_mri_seed) once per forward",
            "results_defined_at": "validation.loader.chunk_size: 1 (noise depends on chunk place)",
            "training": "DSM, lambda(sigma) = sigma^2, on S^H F^H of the target",
            "timestep": "ignored (rung read from mask)",
            "dc": "SENSE Landweber step after every PC update, then generator hard DC",
            "deviations": [
                "prior: one joint 2-channel complex score model trained on complex "
                "SENSE-combined images (the paper trains on magnitude images and applies the "
                "score to the real and imaginary parts separately)",
                f"denoiser: {VE_FORM} (D = x_t - sigma * net) on the VP-scaled input, time "
                f"conditioning t * {SCORE_MRI_TIME_SCALE}",
                f"network: registry {SCORE_NETWORK_MODEL} residual time-conditioned U-Net, "
                "smaller than NCSN++ (no FIR resampling, no attention)",
                "multi-coil: the paper's SENSE-type step (Algorithm 3) after every update, "
                "not the per-coil or hybrid Algorithms 4-5",
                "sigma_max: a configured value to be measured on the training images, not "
                "the paper's 378",
                "order: corrector then predictor at each noise level, as in the reference "
                "single-coil code",
                "langevin step size from per-sample norms (the reference averages over the "
                "batch, which couples a slice to its batch-mates)",
            ],
        }

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor | None = None,
        *,
        mask: torch.Tensor | None = None,
        smaps: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """``x`` leads with the rung's coil field ``[B, out_channels, H, W]``; returns that shape."""
        del timesteps  # the rung mask fixes the rung
        if torch.is_grad_enabled():
            raise RuntimeError(
                "backbone_type=score_mri is trained by DSM through ScoreSDEEngine and sampled "
                "under torch.no_grad(); its forward never builds a graph."
            )
        if mask is None or smaps is None:
            missing = "mask" if mask is None else "smaps"
            raise ValueError(
                f"backbone_type=score_mri needs the rung mask and the coil maps; no `{missing}` "
                "reached forward()."
            )
        with physics_precision(x.device):
            field = interleaved_to_complex(self._linear(x[:, : self.out_channels].float()))
            maps = complex_coil_maps(smaps, field.shape[1], backbone="score_mri")
            support = support_plane(mask)
            sampler = get_sampler(
                "pc_sampler_consistency",
                score_fn=lambda z, t: ve_score(
                    self.net, self.sde, z, t, SCORE_MRI_TIME_SCALE, form=VE_FORM
                ),
                sde=self.sde,
                n_steps=self.num_steps,
                consistency="sense_complex",
                snr=self.snr,
                corrector_steps=self.corrector_steps,
                dc_weight=self.dc_weight,
            )
            generator = torch.Generator(device=x.device).manual_seed(self.seed)
            b, _, h, w = field.shape
            image = sampler.sample(
                field.to(torch.complex64) * support,
                support,
                shape=(b, 2, h, w),
                maps=maps,
                generator=generator,
            )
            kspace = complex_to_interleaved(
                MulticoilEIOperator(maps, None, where=_WHERE).forward(image)
            )
            if self.kspace_log_scaled:
                kspace = compress_kspace_log(kspace, channel_dim=1)
        return kspace.to(x.dtype)

    def get_output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (input_shape[0], self.out_channels, *input_shape[2:])

    @property
    def name(self) -> str:
        return "ScoreMRI"
