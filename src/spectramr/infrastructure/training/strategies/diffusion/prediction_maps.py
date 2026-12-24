"""Coil-map stage of the validation prediction pass."""

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.core.tensor_memo import TensorMemo
from spectramr.infrastructure.physics.coil_sensitivity import (
    prepare_smaps_for_kspace_conditioning,
    smaps_kspace_spectrum,
)
from spectramr.infrastructure.physics.rung_measurable_calibration import (
    require_rung_measurable_maps,
)
from spectramr.infrastructure.training.strategies.diffusion.config_reads import resolved_once
from spectramr.infrastructure.training.strategies.diffusion.metric_merge import (
    _maps_in_input_layout,
)
from spectramr.infrastructure.training.strategies.validation_chunking import forward_in_chunks
from spectramr.infrastructure.validation.cohort_scope import is_kspace_filling_cohort
from spectramr.models.diffusion.reverse_path import takes_coil_maps


def coil_maps(self, ctx):
    _with_maps = ctx._with_maps
    gen_kwargs = ctx.gen_kwargs
    input_batch = ctx.input_batch
    model_input = ctx.model_input
    # [STATIC S-MAP CONDITIONING]
    # In validation, dynamically calculate ESPIRiT maps from the input_batch.
    # Must mirror the training path (_prepare_diffusion_inputs L1511) which
    # always estimates + concatenates smaps for kspace_cold_diffusion models.
    # Previous gate `in_channels == 16` was wrong for cross-contrast configs
    # where in_channels=32 (16 kspace + 16 smaps).
    #
    # Bound unconditionally: the multi-step reverse-sampling branch
    # below forwards ``smaps`` to ``gen.sample()``, and its own guard is
    # a SEPARATE expression. Leaving the name bound only inside this
    # block makes the two guards' agreement load-bearing, which is a
    # NameError waiting on the first arm that separates them.
    smaps = None
    if takes_coil_maps(self.config.model.model_type):
        # The source training calibrates from, so a checkpoint is graded with
        # the maps it trained with.
        if resolved_once(self, "kspace_filling_cohort", is_kspace_filling_cohort):
            require_rung_measurable_maps(
                self.config,
                getattr(unwrap_model(self.generator_model), "kspace_process", None),
                input_batch,
                self._rung_mask,
            )
        smaps = self._smaps_from_measured_input(input_batch)

        # Persist the complex S-maps so downstream consumers
        # (`_compute_validation_metrics` losses like `sense_adjoint_l1`
        # and metrics_mixin's `ifft_sense_adjoint` transform) can read
        # them. Without this, both paths see `None` and silently degrade
        # — `sense_adjoint_l1` returns 0 and `ifft_sense_adjoint`
        # falls back to per-coil iFFT magnitude (CLAUDE.md #9).
        # NOTE: do NOT also write _cached_smaps here — it causes a
        # validation-batch smaps to persist across the
        # validation→training boundary and crash sense_adjoint at
        # the first training step (iter-1001 tensor-a(2) vs b(36)).
        self._current_smaps = smaps
        # Hand the generator THIS batch's maps, as training does. Without
        # them its SENSE projection falls back to the maps it cached on
        # the last training forward, which belong to other subjects.
        gen_kwargs["smaps"] = smaps

        # Domain translation, once per map set: every rung then hands the reverse
        # loop the same tensor, whose spectrum is transformed once (below).
        real_input = not torch.is_complex(model_input)
        if torch.is_complex(smaps) == real_input:
            memo = vars(self).get("_conditioning_maps_memo")
            if memo is None:
                memo = self._conditioning_maps_memo = TensorMemo()
            smaps = memo.get_or_compute(
                smaps,
                lambda maps=smaps: _maps_in_input_layout(maps, real_input),
                real_input,
            )
        spectrum = smaps_kspace_spectrum(smaps)

        # [DOMAIN] Mirror the training path exactly (see
        # ``_prepare_diffusion_inputs``): the maps are image-domain and
        # ``model_input`` is k-space, so FFT + level-match + amplitude
        # cap before the concat.  Skipping it here would reintroduce a
        # train/val skew — the same class of defect as #1295.
        def _with_maps(measurement: torch.Tensor) -> torch.Tensor:
            smaps_k, _ = prepare_smaps_for_kspace_conditioning(
                smaps.detach(), measurement, channel_dim=1, spectrum=spectrum
            )
            return torch.cat([measurement, smaps_k], dim=1)

        model_input = _with_maps(model_input)

    # [OOM FIX] Process large batches (e.g. 18 slices from 5D→4D flatten) in
    # micro-chunks to stay within GPU memory budget.  val_chunk_size=2 uses ~1/9
    # of the peak allocation compared to running all 18 slices at once.
    val_chunk_size = self.config.validation.loader.chunk_size

    def _forward_chunked(x_inp, ts, is_latent, gkw):
        return forward_in_chunks(
            lambda x, t, kw: self._forward_through_model(
                x, timesteps=t, is_latent_diffusion=is_latent, gen_kwargs=kw
            ),
            x_inp,
            ts,
            gkw,
            val_chunk_size,
        )

    ctx._forward_chunked = _forward_chunked
    ctx._with_maps = _with_maps
    ctx.model_input = model_input
    ctx.smaps = smaps
    ctx.val_chunk_size = val_chunk_size
