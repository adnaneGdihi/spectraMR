"""CDiffMR adapter — Huang et al. 2023 baseline.

Plan: ``TODO/backlog_baseline_replication_experiment_11.md`` Phase B.

Wraps the upstream CDiffMR UNet from
``external/baselines/cdiffmr/models/network/cdiffmr/network_cdiff_unet2.py``
so it consumes this repo's canonical data layout (``[B, 2, H, W]`` complex,
``fft2c``-centred) without re-implementing the inner architecture.

Huang J, Aviles-Rivero AI, Schönlieb C-B, Yang G. "CDiffMR: Can we Replace
the Gaussian Noise with K-space Undersampling for Fast MRI?" Upstream:
https://github.com/ayanglab/CDiffMR (submodule under
``external/baselines/cdiffmr/``).

Training and validation both run the authors' ``GaussianDiffusion``
(``cdm_ksu_m05.py``) through :class:`~spectramr_baselines.strategy.UpstreamProcessStrategy`:
its log-sampling-rate mask ladder, its uniform timestep draw and its ``x0_step_down``
reverse routine. What this adapter adds is the peak-magnitude normalisation of
``preprocess_normalisation``, so the network sees the inputs it was designed for and the
output is returned in the target's units.

Validation runs on the authors' OWN Cartesian mask ladder (``VALIDATION_MASK_SOURCE =
own_ladder``): at cohort level R the measurement mask is the ladder's rung
:func:`start_rung` ``(R, T)``, the sampler starts there seeded from that measurement, and
the authors' ``is_dc`` data consistency is on. Their sampler re-degrades its seed with its
own rung mask and never refills a line that mask keeps, so a mask from any other table
(the cohort's) would leave its kept-but-unmeasured lines empty; on its own rung the
re-degradation is the identity. The training step never calls the DC branch (it is
commented out upstream), so training is unchanged by it.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

import torch

from spectramr.models.baselines._base import (
    BaselineAdapter,
    CoilHandling,
    FFTNorm,
    UpstreamLossFamily,
    ValidationMaskSource,
)
from spectramr.models.registry import register_model
from spectramr_baselines._cdiffmr_upstream import (
    _default_opt,
    _load_upstream_model_class,
    _load_upstream_process_class,
    _upstream_option_dict,
)
from spectramr_baselines._normalization import (
    peak_magnitude,
    require_image_size,
    zero_filled,
)

_RESOLUTION_KEY = "model.model_kwargs.resolution"


#: The ladder's last rung samples ``10**-2`` of the lines: ``logspace(-2, 0, T + 1)``.
_LADDER_MAX_ACCELERATION = 100.0


def start_rung(acceleration: float, num_steps: int) -> int:
    """The ``LogSamplingRate`` rung whose sampling rate is ``1 / acceleration``, rounded up.

    Rung ``t`` samples ``100 ** (-t / T)`` of the lines, so ``t' = ceil(T ln R / ln 100)``
    clamped to ``[1, T]``: the first rung at least as sparse as the measurement. The
    authors' code takes the starting rung from the option file and ships none.
    """
    if acceleration < 1:
        raise ValueError(f"An acceleration below 1 samples more than the plane: {acceleration}.")
    rung = math.ceil(num_steps * math.log(acceleration) / math.log(_LADDER_MAX_ACCELERATION))
    return min(num_steps, max(1, rung))


def _complex_to_real(x: torch.Tensor) -> torch.Tensor:
    """Convert complex ``[B, C, H, W]`` to real ``[B, 2*C, H, W]`` (real|imag stacked)."""
    if torch.is_complex(x):
        return torch.cat([x.real, x.imag], dim=1)
    return x


def _real_to_complex(x: torch.Tensor, out_channels: int) -> torch.Tensor:
    """Convert real ``[B, 2*C, H, W]`` back to complex ``[B, C, H, W]``."""
    if torch.is_complex(x):
        return x
    real, imag = torch.chunk(x, 2, dim=1)
    return torch.complex(real, imag)


@register_model(name="cdiffmr_baseline", training_mode="cold_diffusion", output_domain="image")
class CDiffMRBaseline(BaselineAdapter):
    """CDiffMR (Huang 2023) — cascaded diffusion MRI baseline."""

    REPO_NAME = "cdiffmr"
    PAPER_REF = "Huang2023:CDiffMR"
    #: published option file selects fMRI_Ran_AF4_CF0.08_PE320 -- the `random` family.
    PREFERRED_MASK_TYPE = "random_cartesian"
    PREFERRED_FFT_NORM = FFTNorm.ORTHO
    COIL_HANDLING = CoilHandling.RSS
    # `lossfn_type: "l1"` with `lossfn_weight: 1.0` and `alpha: 1`, `beta: null`,
    # `gamma: null` -- so `total_loss` (model_cdiffmr_ksu_m04.py:127) reduces to a
    # single unweighted L1 between the reconstruction and the clean image.
    UPSTREAM_LOSS_FAMILY = UpstreamLossFamily.L1
    VALIDATION_MASK_SOURCE = ValidationMaskSource.OWN_LADDER

    def __init__(
        self,
        *,
        in_channels: int = 2,
        out_channels: int = 2,
        resolution: int = 256,
        num_steps: int = 100,
        opt_overrides: dict[str, Any] | None = None,
        **kwargs: object,
    ) -> None:
        """Build the upstream UNet."""
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.resolution = resolution
        self.num_steps = num_steps
        self._record_unconsumed(kwargs)
        #: Per validation level: ``(start rung, grid lines, kept lines)``, for :meth:`provenance`.
        self.validation_rungs: dict[float, tuple[int, int, int]] = {}

        # The upstream ``Model`` UNet expects an ``opt`` dict with a small
        # set of keys. We coerce our typed kwargs into that shape and let
        # the caller override individual fields via ``opt_overrides``.
        opt = _default_opt(resolution, in_channels, out_channels)
        if opt_overrides:
            opt.update(opt_overrides)
        self._opt = opt
        self._upstream_process: object | None = None
        ModelCls = _load_upstream_model_class()
        self.upstream = ModelCls(opt)

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor | None = None,
        *args: object,
        t: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        """Single denoise-step through the upstream UNet.

        Args:
            x: Image tensor. Accepts either complex ``[B, C, H, W]`` (canonical
                MRI layout) or real ``[B, 2*C, H, W]`` (upstream native layout).
            timesteps: Diffusion timesteps as a 1-D long tensor ``[B]``.
                Named for the kwarg the strategies probe for: both
                ``DiffusionTrainingStrategy`` and ``GraphColdDiffusionStrategy``
                ask ``_callable_accepts_kwarg(forward, "timesteps")``, which
                returns True for any ``**kwargs`` signature -- so under the old
                name ``t`` the value landed in ``**kwargs`` and was dropped,
                pinning every step to t=0 (#2086).
            t: Upstream's spelling, accepted keyword-only so callers written
                against the vendored signature still bind.

        Returns:
            Reconstructed tensor in the same dtype family as the input
            (complex in → complex out, real in → real out).

        Note:
            This implements one denoise step, not the full reverse-diffusion
            sampling loop. The full loop requires a trained checkpoint and
            the upstream ``CDiffMR`` trainer-class wrapper; see
            ``external/baselines/cdiffmr/main_test_cdfiimr_ksu_FastMRI_complex.py``
            for that path.
        """
        input_was_complex = torch.is_complex(x)
        x_real = _complex_to_real(x)
        if timesteps is None:
            timesteps = t
        if timesteps is None:
            timesteps = torch.zeros(x_real.shape[0], dtype=torch.long, device=x_real.device)
        # Upstream's own guard (`network_cdiff_unet2.py`) is a bare `assert` with an
        # empty message; this one names the two config keys that must agree.
        require_image_size(x_real, self.resolution, type(self).__name__, _RESOLUTION_KEY)
        out_real = self.upstream(x_real, timesteps)
        if input_was_complex:
            return _real_to_complex(out_real, self.out_channels)
        return out_real

    def _process(self) -> object:
        """Upstream's ``GaussianDiffusion``, built once against the paper's option file.

        Built lazily rather than in ``__init__`` so an arm that only wants the network
        (an architecture comparison) does not pay the isolated import or the mask-ladder
        construction, and so the ladder is built on the device the first step runs on.
        """
        if self._upstream_process is None:
            process_cls = _load_upstream_process_class()
            opt = copy.deepcopy(_upstream_option_dict())
            opt["diffusion"]["time_step"] = self.num_steps
            opt["diffusion"]["degradation"]["pe"] = self.resolution
            opt["diffusion"]["degradation"]["fe"] = self.resolution
            # Re-imposes the measured lines on x0 at every reverse step; training never reads it.
            opt["denoise_fn"]["condition"]["is_dc"] = True
            process = process_cls(opt, self.upstream, is_train=True)
            # `process` wraps `self.upstream` as `denoise_fn`, so a plain
            # attribute assignment would register it as an `nn.Module` child and
            # duplicate every parameter into `state_dict()`, which the strict
            # reload in `checkpoint_service`/`checkpoint_director` then refuses.
            # `object.__setattr__` keeps it off the module graph.
            object.__setattr__(self, "_upstream_process", process)
        return self._upstream_process

    def training_loss(
        self,
        x_0: torch.Tensor,
        batch: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """``GaussianDiffusion.forward`` plus the L1 its trainer applies to the result.

        Upstream splits these across two files: the diffusion object returns
        ``(x_ksu, x_recon)`` (``cdm_ksu_m05.py:405``) and the trainer computes
        ``lossfn_weight * alpha * L1(x_recon, x_start)`` (``model_cdiffmr_ksu_m04.py:229``
        and ``:146``), with the option file setting both multipliers to 1. Calling the
        object gives the paper's degradation, its uniform timestep draw and its
        x_0-prediction target; only the two-line reduction is spelled out here.

        Args:
            x_0: Clean image, ``[B, 2, H, W]`` real / imaginary, in any units: it is
                divided by its peak magnitude first, as ``preprocess_normalisation``
                does to every upstream training image.
            batch: Unused -- upstream's training step conditions on nothing. Its three
                conditioning branches are commented out in the source and ``false`` in
                the option file.

        Returns:
            The scalar L1 between upstream's reconstruction and ``x_0``.
        """
        del batch
        require_image_size(x_0, self.resolution, type(self).__name__, _RESOLUTION_KEY)
        x_0 = x_0 / peak_magnitude(x_0)
        _x_ksu, x_recon = self._process()(x_0)
        return torch.nn.functional.l1_loss(x_recon, x_0)

    def sample(
        self,
        x_start: torch.Tensor,
        x_obs: torch.Tensor,
        mask: torch.Tensor,
        *,
        batch_size: int = 1,
        timesteps: int | None = None,
    ) -> torch.Tensor:
        """Full CDiffMR reverse-diffusion sampling loop.

        Delegates to ``GaussianDiffusion.sample`` -- the object ``_process()``
        already builds for :meth:`training_loss`, with ``is_dc`` on -- rather than the
        ``CDM_KSU`` trainer wrapper (``models/model/cdiffmr/cdm_ksu_m05.py``), whose
        ``CharbonnierLoss``/``SSIMLoss``/wandb machinery belongs to training a
        checkpoint. ``x_obs`` is the zero-filled measurement image and ``mask`` its
        ``[1, 1, H, W]`` centred k-space mask; upstream's ``condition_dc`` transforms
        every axis, so one slice per call.

        Raises:
            RuntimeError: upstream hard-codes ``.cuda()`` on its per-step timestep
                tensor (``cdm_ksu_m05.py``), so the loop cannot run off an
                accelerator.
        """
        if x_start.device.type != "cuda":
            raise RuntimeError(
                f"{type(self).__name__}.sample calls upstream GaussianDiffusion.sample, "
                "which hard-codes `.cuda()` on its per-step timestep tensor "
                f"(cdm_ksu_m05.py), so it cannot run on {x_start.device}. Run this arm "
                "on an accelerator (non-negotiable 9b)."
            )
        return self._reverse(x_start, x_obs, mask, batch_size, timesteps)

    def _reverse(
        self,
        x_start: torch.Tensor,
        x_obs: torch.Tensor,
        mask: torch.Tensor,
        batch_size: int,
        timesteps: int | None,
    ) -> torch.Tensor:
        """``GaussianDiffusion.sample`` behind :meth:`sample`'s accelerator guard."""
        x_real = _complex_to_real(x_start)
        require_image_size(x_real, self.resolution, type(self).__name__, _RESOLUTION_KEY)
        t = self.num_steps if timesteps is None else timesteps
        _x_t, _direct_recon, x_recon = self._process().sample(
            x_real, x_obs=x_obs, mask=mask, batch_size=batch_size, t=t
        )
        if torch.is_complex(x_start):
            return _real_to_complex(x_recon, self.out_channels)
        return x_recon

    def provenance(self) -> dict[str, str]:
        """The base record plus the sampling knobs validation runs with."""
        record = super().provenance()
        record["is_dc"] = "true"
        record["validation_mask"] = "own LogSamplingRate ladder, rung ceil(T ln R / ln 100)"
        record["validation_rungs"] = ", ".join(
            f"R={level:g}: t={t}, realised R={grid}/{kept}={grid / kept:.3g}"
            for level, (t, grid, kept) in sorted(self.validation_rungs.items())
        )
        return record

    def validation_mask(
        self, level: float, shape: tuple[int, ...], device: torch.device
    ) -> torch.Tensor:
        """The ladder's own rung mask at :func:`start_rung` ``(level, T)``, ``[1, 1, H, W]``.

        Read from the mask table ``GaussianDiffusion`` built (``ksu_masks``), not regenerated.
        """
        require_image_size(
            torch.empty(shape[-2:]), self.resolution, type(self).__name__, _RESOLUTION_KEY
        )
        rung = start_rung(float(level), self.num_steps)
        table = self._process().ksu_masks[rung]
        return table.reshape(1, 1, *table.shape[-2:]).to(device=device, dtype=torch.float32)

    def validation_sample(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch: dict[str, torch.Tensor] | None = None,
        *,
        mask: torch.Tensor,
        acceleration: float,
        slice_keys: Sequence[str] | None = None,
    ) -> torch.Tensor:
        """Reconstruct ``fft2c(input) * mask`` as the upstream test script does, in input units.

        ``main_test_cdfiimr_ksu_FastMRI_complex.py`` normalises the image by its peak
        magnitude, zero-fills it through the acquisition mask and calls
        ``sample(x_start=x_obs, x_obs=x_obs, mask=mask, t=samplng_step)``. The same runs
        here per slice with ``t = start_rung(acceleration, T)``; ``mask`` must be that
        rung's own mask (:meth:`validation_mask`). ``target_batch`` is only scored.

        Raises:
            ValueError: ``mask`` is not the ladder's mask at that rung.
        """
        # The sampler is deterministic, so no slice key seeds anything here.
        del target_batch, batch, slice_keys
        t = start_rung(float(acceleration), self.num_steps)
        own = self.validation_mask(acceleration, tuple(input_batch.shape), input_batch.device)
        masks = mask.to(input_batch.device).expand(input_batch.shape[0], 1, -1, -1).float()
        if not torch.equal(masks, own.expand_as(masks)):
            raise ValueError(
                f"CDiffMR level R={acceleration} must be measured with its own ladder's rung "
                f"t={t} mask; its sampler leaves any other mask's lines unfilled."
            )
        scale = peak_magnitude(input_batch)
        x = input_batch / scale
        slices = []
        # One slice per reverse loop: a whole validation volume (18 slices on M4Raw)
        # asked the upstream UNet for a 10 GiB activation and ran out of memory.
        for i in range(x.shape[0]):
            m = masks[i : i + 1]
            x_obs = zero_filled(x[i : i + 1], m)
            slices.append(self.sample(x_obs, x_obs=x_obs, mask=m, batch_size=1, timesteps=t))
        grid = int(own.shape[-1])
        self.validation_rungs[float(acceleration)] = (t, grid, int(own[0, 0, 0].sum()))
        return torch.cat(slices, dim=0) * scale


__all__ = ["CDiffMRBaseline"]
