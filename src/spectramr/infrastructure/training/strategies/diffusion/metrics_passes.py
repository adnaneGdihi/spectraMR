"""Stage 5 of the validation metric pass: the metric computations."""

from spectramr.infrastructure.training.strategies.diffusion.config_reads import (
    noise_sigma_source,
    resolved_once,
)
from spectramr.infrastructure.training.strategies.guide_gain_seam import guide_references
from spectramr.infrastructure.training.strategies.input_noise_gain_seam import gain_references
from spectramr.infrastructure.training.strategies.residual_calibration_pass import CalibrationRung
from spectramr.infrastructure.training.strategies.residual_ensemble_seam import (
    ResidualRung,
    noise_factor,
)
from spectramr.infrastructure.training.utils.coil_reference import reference_image, reference_views
from spectramr.infrastructure.training.utils.coil_scoring_basis import to_raw_basis
from spectramr.infrastructure.training.utils.metric_data_range import physical_unit_data_range
from spectramr.infrastructure.training.utils.support_metrics import SupportScorer


def metric_passes(self, ctx):
    _calibration = ctx._calibration
    _decompress_scored = ctx._decompress_scored
    _gain_proposals = ctx._gain_proposals
    _heldout_for_metrics = ctx._heldout_for_metrics
    _maps_kw = ctx._maps_kw
    _reference = ctx._reference
    _reference_maps = ctx._reference_maps
    _residual = ctx._residual
    _rung_mask = ctx._rung_mask
    _score_maps = ctx._score_maps
    batch_idx = ctx.batch_idx
    denom_scale = ctx.denom_scale
    emit_reports = ctx.emit_reports
    hr_fakes_for_metrics = ctx.hr_fakes_for_metrics
    is_cold_diffusion = ctx.is_cold_diffusion
    metric_views = ctx.metric_views
    metrics = ctx.metrics
    target_for_metrics = ctx.target_for_metrics
    target_transformed = ctx.target_transformed
    val_config = ctx.val_config
    zf_for_metrics = ctx.zf_for_metrics
    computer = self.validation_metrics_computer

    # The one ``.item()`` is the only sync of the range. Under eval_keep_reference:
    # full it is read before the kept-support zeroing, so one range spans every row.
    range_target = (
        target_transformed if _reference is None else reference_image(_reference, _reference_maps)
    )
    dynamic_data_range = physical_unit_data_range(range_target).item()

    # --- zero-filled baseline -------------------------------
    #
    # Ordered BEFORE the primary compute on purpose:
    # ``ValidationMetricsComputer.compute`` clears
    # ``last_not_applicable`` per call, and ``training_loop.py``
    # reads that attribute after validation. A subset call placed
    # after the full one would leave the N/A reporter able to see
    # only ``psnr``/``hfen``.
    #
    # ``_apply_metric_transforms`` is the SAME call the prediction
    # crosses -- so when the arm grades in image domain the ZF is
    # ``|ifft2c(masked_input)|`` produced by the configured
    # transform, and when the arm grades with ``transform: none``
    # the ZF is graded in k-space too. Comparability with
    # ``val_<k>`` is what makes the number mean anything, so it is
    # the transform, not a hard-coded IFFT, that decides.
    # ``target_transformed`` is REUSED rather than taken from this
    # call's second return value, and ``dynamic_data_range`` is
    # reused rather than re-measured off the baseline: either
    # re-derivation would put ``val_zf_psnr`` on a different axis
    # from ``val_psnr`` while still looking like a PSNR.
    zf_metrics: dict[str, float] = {}
    if zf_for_metrics is not None:
        zf_computer = computer
        if _reference is not None:
            # Support-normalised over the same kept support as the prediction.
            zf_transformed = reference_views(zf_for_metrics, _reference, _reference_maps).pred
            zf_computer = SupportScorer(computer, metric_views.support)
        else:
            zf_transformed, _ = self._apply_metric_transforms(
                zf_for_metrics, target_for_metrics, val_config, **_maps_kw
            )
        zf_metrics = dict(
            zf_computer.compute(
                zf_transformed,
                target_transformed,
                data_range=dynamic_data_range,
                only=self._ZF_BASELINE_METRICS,
            )
        )
    _zf_image = dict(zf_metrics) if zf_for_metrics is not None else None

    # Measurement-aware metrics need the sampling mask and the
    # acquired k-space; both come from the stashed measurement and
    # its rung mask. They are computed on the complex coil-combined
    # images, not on the magnitude the arm's metric transform hands
    # the main computer (cohort review 2026-09-02).
    #
    # The BASELINE crosses the same seam as the prediction, so the
    # ``val_zf_delta_*`` loop below mints a delta for each of them.
    # That delta is the reportable number: the Fourier null-space
    # projector is only a dominant-subspace approximation on
    # multi-coil data, and both sides carry the identical bias, so it
    # largely cancels in the difference but not in either raw value.
    #
    # Ordered BEFORE the primary compute for the same reason the ZF
    # subset above is: ``compute`` clears ``last_not_applicable`` per
    # call and ``training_loop.py`` reads it after validation, so the
    # FULL pass has to be the last one. It was not -- this seam ran
    # after it, leaving the N/A reporter describing this subset
    # instead of the arm's whole metric set.
    measurement_aware: dict[str, float] = {}
    _model_refs, _zf_refs = gain_references(_heldout_for_metrics, _gain_proposals)
    _model_refs = guide_references(_model_refs, ctx._guide_proposals)
    if isinstance(_calibration, CalibrationRung) and emit_reports:
        _unw = self._scoring_unwhitener
        self._calibration_pass.add(
            _calibration,
            mu=hr_fakes_for_metrics,
            heldout=_heldout_for_metrics,
            to_scoring_basis=lambda t, rows: (
                to_raw_basis(t, None if _unw is None else _unw[rows.to(_unw.device)])
                * denom_scale[rows.to(denom_scale.device)].to(t.real.dtype)
            ),
            noise_factor=self._scoring_noise_factor(
                noise_factor(
                    resolved_once(self, "noise_sigma_source", noise_sigma_source),
                    _calibration.noise_sigma,
                    _calibration.smaps.shape[1],
                ),
                denom_scale,
            ),
        )
    if isinstance(_residual, ResidualRung):
        # The model pass only: the zero-filled and measured-map passes exclude the
        # sampler names, whose value would not describe their prediction.
        _model_refs = {
            **_model_refs,
            **self._residual_references(
                _residual,
                hr_fakes_for_metrics,
                denom_scale,
                _decompress_scored,
                _heldout_for_metrics,
                _rung_mask,
                check=batch_idx == 0 and emit_reports,
            ),
        }
    if is_cold_diffusion and zf_for_metrics is not None:
        zf_metrics.update(
            self._measurement_aware_metrics(
                zf_for_metrics,
                target_for_metrics,
                zf_for_metrics,
                computer,
                _rung_mask,
                smaps=_score_maps,
                references=_zf_refs,
            )
        )
        measurement_aware = self._measurement_aware_metrics(
            hr_fakes_for_metrics,
            target_for_metrics,
            zf_for_metrics,
            computer,
            _rung_mask,
            smaps=_score_maps,
            references=_model_refs,
            score_sampler=True,
        )

    for _zf_k, _zf_v in zf_metrics.items():
        metrics[f"val_zf_{_zf_k}"] = _zf_v
    ctx._model_refs = _model_refs
    ctx._zf_image = _zf_image
    ctx.computer = computer
    ctx.dynamic_data_range = dynamic_data_range
    ctx.measurement_aware = measurement_aware
    ctx.range_target = range_target
    ctx.zf_metrics = zf_metrics
