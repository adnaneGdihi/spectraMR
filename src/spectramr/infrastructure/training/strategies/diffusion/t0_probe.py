"""The t=0 pre-data-consistency probe of DiffusionTrainingStrategy."""

from typing import Any

import torch

from spectramr.core.metrics.guide_gain import GUIDE_GAIN_METRICS
from spectramr.core.metrics.heldout_ring_judge import HELDOUT_RING_METRICS
from spectramr.core.metrics.heldout_sampler_judge import SAMPLER_JUDGE_METRICS
from spectramr.core.metrics.heldout_selector import COMPOSITES
from spectramr.core.metrics.input_noise_gain import INPUT_NOISE_GAIN_METRICS
from spectramr.infrastructure.training.strategies.diffusion.metric_merge import (
    drop_unmeasured_band_metrics,
)
from spectramr.infrastructure.training.strategies.mixins.validation_targets import (
    score_validation_targets,
)
from spectramr.infrastructure.training.t0_predc_probe import (
    build_t0_timesteps,
    generator_exposes_pre_dc,
    run_t0_predc_probe,
)
from spectramr.models.diffusion.cold_rung import rung_mask, rung_measurement


def _cold_rung_input_and_mask(
    self,
    process: Any,
    timestep: torch.Tensor,
    input_batch: torch.Tensor,
    measured: torch.Tensor | None,
    *,
    verify: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The measurement and mask the forward process realises at ``timestep``.

    One owner for the cascade rungs and the t=0 probe, so both hand the model
    the degradation it trained on at that timestep.
    """
    # An off-grid process is validated on the degradation it trained on.
    own = rung_measurement(process, timestep, input_batch) if input_batch.dim() == 4 else None
    if own is not None:
        return own
    if measured is not None:
        # The rung mask over the acquired lines, through the owner predict
        # calls too (#2883), so `predict --acceleration R` masks alike.
        mask = rung_mask(process, timestep, input_batch, measured).to(
            self.device, non_blocking=True
        )
    else:
        mask = self.generate_and_process_mask(
            batch_size=input_batch.shape[0],
            timesteps=timestep,
            target_shape=input_batch.shape,
            current_step=0,
            batch_data=None,
        )
    # Apply masking to the INPUT (already undersampled), not target
    return self._apply_masking_and_verify(input_batch, mask, verify=verify), mask


def _t0_pre_dc_probe_metrics(
    self,
    target_batch: torch.Tensor,
    input_batch: torch.Tensor,
    batch_data: Any,
    scale_factor: torch.Tensor,
    batch_idx: int,
) -> dict[str, float]:
    """Score the terminal (t=0) rung pre-DC, as ``val_t0_predc_*``.

    The sampler never evaluates the model at t=0 under ``dc_method: hard``
    (the reveal at t=1 is total and the last step is inert), and after DC at
    t=0 every bin is acquired so the output IS the input. Both halves of the
    terminal rung -- the one gradient-carrying loss and the only denoising
    the arm is asked to learn -- are therefore invisible to every existing
    readout. This makes them a number.

    Returns ``{}`` when the generator exposes no pre-DC proposal. That
    decision is read off the model class, so every rank reaches the same
    answer: ``train.py:_all_reduce_val_metrics`` packs ``sorted(keys)`` into
    a tensor and all-reduces POSITIONALLY, and a rank-dependent key set
    reduces mismatched-length tensors -- a hang, or one metric's value
    landing under another metric's name. Never an error.
    """
    # Unwrap DataParallel / DistributedDataParallel: the capability lives on
    # the real module, and a wrapper would report "no pre-DC" on every rank
    # -- consistent, so no hang, but a silently empty readout. Calling the
    # unwrapped module also keeps the probe out of DDP's reducer
    # bookkeeping; it is a no_grad eval forward with nothing to synchronise.
    generator = (
        self.generator_model.module
        if hasattr(self.generator_model, "module")
        else self.generator_model
    )
    if not generator_exposes_pre_dc(generator):
        return {}

    # The mask the forward process realises at t=0: all-ones only when
    # ``base_acceleration == 1``. A step schedule with R(0) > 1 trains the
    # terminal rung on a masked input, and an all-ones probe would score a
    # forward the model never saw.
    process = getattr(generator, "kspace_process", None)
    measured = (
        process.acquired_support(input_batch)
        if hasattr(process, "acquired_support") and input_batch.dim() == 4
        else None
    )
    model_input, mask = self._cold_rung_input_and_mask(
        process,
        build_t0_timesteps(int(input_batch.shape[0]), input_batch.device),
        input_batch,
        measured,
        verify=False,
    )
    forward_kwargs = self._build_generator_kwargs(
        is_cold_diffusion=self._is_cold_diffusion(),
        is_latent_diffusion=False,
        input_batch=model_input,
        target_batch=target_batch,
        batch_data=batch_data,
        mask=mask,
        acquired=self._acquired_plane_of(input_batch),
    )

    def _score(prediction: torch.Tensor, timesteps: torch.Tensor):
        # The one metrics seam, not a second implementation of scoring
        # (non-negotiable 17). ``emit_reports=False`` because that seam also
        # feeds the report case recorder and the TensorBoard renders; a
        # second call would add a row per batch and, at
        # ``cascade_level=None``, overwrite the cascade images.
        #
        # The seam reads the producing mask and measurement from the stashes and
        # clears them, so by now the last rung has taken its own. Stash the ones
        # this prediction was made with: without the mask ``null_space_content``
        # raises, and without the measurement (the whole input, at t=0) the
        # measurement-aware pass is skipped and the kept acquired-bin error is nan.
        self._rung_mask = mask
        self._zf_measurement = model_input
        self._rung_acquired = self._acquired_plane_of(input_batch)
        with self.validation_metrics_computer.skip_in_subsets(_unscored_names(self)):
            metrics = score_validation_targets(
                self,
                self._compute_validation_metrics,
                prediction,
                target_batch,
                batch_data,
                input_batch=model_input,
                timestep=timesteps,
                scale_factor=scale_factor,
                batch_idx=batch_idx,
                emit_reports=False,
                pre_dc_probe=True,
            )
        return drop_unmeasured_band_metrics(metrics, self._t0_probe_dropped_metrics())

    # The probe's batch is the depth flatten and its mask is all-ones, so it
    # is the densest forward of the sweep and it runs last, after the
    # cascade has already filled the card. Chunk it on the same knob the
    # cascade rungs use; an unchunked pass here was the one validation
    # forward that ignored it.
    _val_cfg = self.config.validation
    _chunk_size = int((_val_cfg.loader.chunk_size if _val_cfg else 0) or 0) or 1

    return run_t0_predc_probe(
        generator=generator,
        model_input=model_input,
        forward_kwargs=forward_kwargs,
        score=_score,
        chunk_size=_chunk_size,
    )


#: Dropped names whose pooling-sum columns (``<name>_num`` / ``_den``) the probe still reports.
_EMITS_SUMS: frozenset[str] = frozenset(
    {
        *HELDOUT_RING_METRICS,
        *COMPOSITES,
        *SAMPLER_JUDGE_METRICS,
        *INPUT_NOISE_GAIN_METRICS,
        *GUIDE_GAIN_METRICS,
    }
)


def _unscored_names(self) -> frozenset[str]:
    """The dropped names the probe need not compute: no column it returns reads them."""
    # An off-grid arm relabels these columns, and the relabelled ones are reported.
    if self._process_degrades_off_grid():
        return frozenset()
    return frozenset(self._t0_probe_dropped_metrics()) - _EMITS_SUMS


def _t0_probe_dropped_metrics(cls) -> tuple[str, ...]:
    """The measurement-aware names the t=0 probe drops: all but the acquired-bin error."""
    return tuple(n for n in cls._MEASUREMENT_AWARE_METRICS if n not in cls._T0_PROBE_KEPT_METRICS)
