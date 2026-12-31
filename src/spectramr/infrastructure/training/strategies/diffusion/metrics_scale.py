"""Stage 1 of the validation metric pass: scale and rung state."""

import torch

from spectramr.data.batch_types import align_scale_to_batch
from spectramr.infrastructure.training.strategies.diffusion.config_reads import resolved_once
from spectramr.infrastructure.training.strategies.guide_gain_seam import guide_declared
from spectramr.infrastructure.training.strategies.input_noise_gain_seam import gain_declared
from spectramr.infrastructure.training.utils.data_adapters import TorchIOAdapter


def scale_and_rung_state(self, ctx):
    emit_reports = ctx.emit_reports
    hr_fakes = ctx.hr_fakes
    scale_factor = ctx.scale_factor
    target_batch = ctx.target_batch
    is_cold_diffusion = self._is_cold_diffusion()

    hr_fakes = hr_fakes.to(target_batch.device)
    # Validation losses are scored in the normalised, log-compressed units the
    # training step scores; the decompressed tensors below feed metrics only.
    # The k-space losses carry ``log_scaled=True`` and decompress internally, so
    # handing them physical-unit tensors applied ``expm1`` twice (~1e23 val_loss).
    loss_pred, loss_target = TorchIOAdapter.ensure_channel_match(hr_fakes, target_batch)

    denom_scale = torch.ones(
        hr_fakes.size(0), 1, 1, 1, device=hr_fakes.device, dtype=hr_fakes.dtype
    )

    # What denom_scale holds, for the k-space export's applied-transform record.
    _scale_source = "none"
    if is_cold_diffusion and self.config.data.processing.enable_kspace_normalization:
        # The caller's scale is the one ``_prepare_validation_data`` resolved through
        # ``loader_normalization``; there is no second way to obtain it here.
        if scale_factor is None:
            raise ValueError(
                "_compute_validation_metrics needs the scale _prepare_validation_data "
                "resolved for this batch; it was called with scale_factor=None."
            )
        _scale_source = "caller"
        # ``hr_fakes`` is per SLICE while the published scale is per SUBJECT.
        denom_scale = align_scale_to_batch(
            scale_factor,
            hr_fakes.size(0),
            field="kspace_scale",
            device=hr_fakes.device,
        ).to(hr_fakes.dtype)

    # Invert the log-compression (if the data pipeline applied it) BEFORE
    # undoing the percentile scale. Forward was k2 = log1p(|k / scale|);
    # the inverse is k = expm1(|k2|) * scale. Skipping the expm1 leaves the
    # prediction in compressed space, so the IFFT'd validation image is
    # dominated by the data-consistency-injected measured DC -> centre blob.
    #
    # ``enable_log_scaling`` is a *declaration*, and applying ``expm1`` on
    # its word alone is the failure #682 keeps reproducing under new
    # symptoms. On a tensor that was never compressed,
    # ``decompress_kspace_log`` clamps the magnitude at
    # ``DECOMPRESS_MAGNITUDE_CEILING`` and ``expm1`` collapses the entire
    # contrast-carrying band onto the single value ``expm1(30) ~ 1.07e13``,
    # leaving a constant-magnitude / varying-phase spectrum whose IFFT is a
    # phase-only render. Measured on this arm's own snapshot tensors: the
    # prediction's magnitude field dropped from 1087 distinct values to 5.
    #
    # This is the render path's *only* pre-IFFT transform, and it is applied
    # to ``log_preds``/``log_targets`` -- the tensors that the saved
    # ``fake_images``/``real_images`` PNGs AND the validation metrics are
    # both derived from. An unverified ``expm1`` here therefore corrupts
    # every validation artifact at once, in silence.
    #
    # ``decompress_for_view`` is the verifying entry point (the same guard
    # the snapshot/figure render paths already use, previously bypassed
    # here): it checks the declaration against ``|k|max`` before acting,
    # skips ``expm1`` with a WARNING naming both diagnoses -- pipeline data
    # declared log-scaled but never compressed, vs. a prediction that
    # diverged in compressed units -- and warns again when decompression
    # fails to expand. It is a no-op when ``log_scaled`` is False and
    # applies its own complex/even-channel shape gate, so the two branches
    # and their duplicated shape tests collapse into one call per tensor.
    #
    # The two ``[LOG-DECOMPRESS]`` INFO diagnostics that used to live here
    # are gone deliberately, not lost: ``LoggingService.setup`` clamps every
    # logger to ``logging.sinks.level``, which is ``warning`` on the arms
    # that reach this path, so neither line could ever be emitted -- while
    # their eagerly-evaluated f-strings still forced three device->host
    # syncs per validation batch. ``decompress_for_view`` reports the same
    # applied-|k|max transition at DEBUG with lazy %-formatting, and raises
    # the *failure* case to WARNING so it survives the clamp.
    from spectramr.infrastructure.training.utils.kspace_view import log_scaling_enabled

    _log_scaled = resolved_once(self, "log_scaled", log_scaling_enabled)

    # Pop (read-and-clear) the k-space the model was actually given, stashed
    # by ``_generate_validation_prediction``. Clearing here as well as at the
    # producer's top makes a stale read structurally impossible in BOTH
    # directions: a rung whose generation never reached the masking step
    # loses its baseline rather than inheriting the previous rung's.
    _zf_measurement = self._zf_measurement
    _rung_mask = self._rung_mask
    _rung_acquired = self._rung_acquired
    _measured_maps = self._rung_measured_maps
    _gain_declared = gain_declared(self.validation_metrics_computer)
    _gain_proposals = self._rung_gain_proposals if _gain_declared else None
    _guide_declared = guide_declared(self.validation_metrics_computer)
    _guide_proposals = self._rung_guide_proposals if _guide_declared else None
    self._zf_measurement = None
    self._rung_mask = None
    self._rung_acquired = None
    self._rung_measured_maps = None
    self._rung_gain_proposals = None
    self._rung_guide_proposals = None
    # The t=0 probe (``emit_reports=False``) scores no gain; a scored rung must carry it.
    if _gain_declared and emit_reports and _gain_proposals is None:
        raise RuntimeError(
            "ring_input_noise_gain_* is declared, but this validation path ran no second "
            "forward on heldout_a; only kspace_cold_diffusion cascade validation does."
        )
    if _guide_declared and emit_reports and _guide_proposals is None:
        raise RuntimeError(
            "ring_guide_gain_* is declared, but this validation path ran no placebo-guide "
            "forward; only kspace_cold_diffusion cascade validation does."
        )
    zf_for_metrics = None
    # Read-and-clear, like the measurement above: the t=0 pre-DC probe
    # scores a DIFFERENT prediction through this method on the same batch
    # (#1682) and must not inherit this rung's spread.
    _ensemble_members = self._ensemble_members
    self._ensemble_members = None
    _residual = self._residual_rung
    self._residual_rung = None
    _calibration = self._calibration_rung
    self._calibration_rung = None
    ensemble_std: torch.Tensor | None = None
    _heldout_for_metrics: dict[str, torch.Tensor] = {}
    self._scoring_unwhitener = None
    self._scoring_noise_cov = None
    # Maps in the scoring basis; None keeps each consumer's own selection.
    _score_maps: torch.Tensor | None = None
    _maps_kw: dict[str, torch.Tensor] = {}
    # eval_keep_reference: full -- the image metrics' full-coil target; None otherwise.
    _reference = None

    # Set below when the target is decompressed, so the ensemble members take
    # the same decision rather than one of their own.
    _decompress_scored = False
    ctx._calibration = _calibration
    ctx._decompress_scored = _decompress_scored
    ctx._ensemble_members = _ensemble_members
    ctx._gain_proposals = _gain_proposals
    ctx._guide_proposals = _guide_proposals
    ctx._heldout_for_metrics = _heldout_for_metrics
    ctx._log_scaled = _log_scaled
    ctx._maps_kw = _maps_kw
    ctx._measured_maps = _measured_maps
    ctx._reference = _reference
    ctx._residual = _residual
    ctx._rung_acquired = _rung_acquired
    ctx._rung_mask = _rung_mask
    ctx._scale_source = _scale_source
    ctx._score_maps = _score_maps
    ctx._zf_measurement = _zf_measurement
    ctx.denom_scale = denom_scale
    ctx.ensemble_std = ensemble_std
    ctx.hr_fakes = hr_fakes
    ctx.is_cold_diffusion = is_cold_diffusion
    ctx.loss_pred = loss_pred
    ctx.loss_target = loss_target
    ctx.zf_for_metrics = zf_for_metrics
