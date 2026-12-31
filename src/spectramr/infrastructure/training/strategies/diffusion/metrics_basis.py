"""Stage 2 of the validation metric pass: scoring basis and references."""

import dataclasses
import logging

import torch

from spectramr.core.metrics.scalar_transfer import fuse_to_host
from spectramr.infrastructure.physics.coil_sensitivity import estimate_smaps_from_measurement
from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
    rendered_validation_input,
)
from spectramr.infrastructure.training.strategies.measured_map_scoring import MeasuredMapStash
from spectramr.infrastructure.training.strategies.mixins.test_kspace_feed import (
    applied_transforms,
    feed_kspace_exporter,
    rung_tag,
)
from spectramr.infrastructure.training.strategies.mixins.validation_context import (
    heldout_presence,
    heldout_repetitions,
)
from spectramr.infrastructure.training.utils.coil_reference import full_coil_reference
from spectramr.infrastructure.training.utils.coil_scoring_basis import (
    batch_unwhitener,
    maps_to_raw_basis,
    to_raw_basis,
    to_raw_basis_all,
)
from spectramr.infrastructure.training.utils.data_adapters import TorchIOAdapter

logger = logging.getLogger(__name__)


def scoring_basis(self, ctx):
    _decompress_scored = ctx._decompress_scored
    _gain_proposals = ctx._gain_proposals
    _guide_proposals = ctx._guide_proposals
    _heldout_for_metrics = ctx._heldout_for_metrics
    _log_scaled = ctx._log_scaled
    _maps_kw = ctx._maps_kw
    _measured_maps = ctx._measured_maps
    _reference = ctx._reference
    _rung_mask = ctx._rung_mask
    _scale_source = ctx._scale_source
    _score_maps = ctx._score_maps
    _zf_measurement = ctx._zf_measurement
    batch_data = ctx.batch_data
    cascade_level = ctx.cascade_level
    denom_scale = ctx.denom_scale
    emit_reports = ctx.emit_reports
    heldout = ctx.heldout
    hr_fakes = ctx.hr_fakes
    input_batch = ctx.input_batch
    is_cold_diffusion = ctx.is_cold_diffusion
    target_batch = ctx.target_batch
    zf_for_metrics = ctx.zf_for_metrics
    if is_cold_diffusion:
        from spectramr.infrastructure.training.utils.kspace_view import (
            decompress_scored_against,
        )

        # One decision, made on the target, for every tensor scored against
        # it: the prediction, the input rendered beside it (#1684) and the
        # zero-filled baseline. Deciding per tensor left a prediction past the
        # compressed-domain ceiling compressed while its target was not.
        _target_before = target_batch
        _heldout = heldout_repetitions(batch_data, target_batch)
        _reference = full_coil_reference(batch_data, target_batch, self.config)
        target_batch, _scored = decompress_scored_against(
            target_batch,
            {
                "pred": hr_fakes,
                "input": input_batch,
                "zf": _zf_measurement,
                "gain_first": None if _gain_proposals is None else _gain_proposals[0],
                "gain_second": None if _gain_proposals is None else _gain_proposals[1],
                "guide_first": None if _guide_proposals is None else _guide_proposals[0],
                "guide_null": None if _guide_proposals is None else _guide_proposals[1],
                "full_coil_reference": None if _reference is None else _reference.kspace,
                **_heldout,
            },
            log_scaled=_log_scaled,
            channel_dim=1,
        )
        _decompress_scored = target_batch is not _target_before
        # The reference skipped the whitening, so it is already in raw coils.
        _reference_kspace = _scored.pop("full_coil_reference")
        if _reference is not None:
            _reference = dataclasses.replace(
                _reference, kspace=_reference_kspace.to(target_batch.device)
            )
        # Scoring basis: raw coils, where predict returns them; the loss above stays
        # in the trained (whitened) basis. The maps follow in _measurement_aware_metrics.
        self._scoring_unwhitener = batch_unwhitener(batch_data, self.config)
        self._scoring_noise_cov = self._scoring_noise_covariance(batch_data, hr_fakes, denom_scale)
        target_batch = to_raw_basis(target_batch, self._scoring_unwhitener)
        _scored = to_raw_basis_all(_scored, self._scoring_unwhitener)
        if self._scoring_unwhitener is not None:
            # Every map a metric combines with crosses too, renormalised to unit RSS.
            _score_maps = maps_to_raw_basis(
                self._select_batch_compatible_smaps(hr_fakes.shape[0]),
                self._scoring_unwhitener,
            )
            _maps_kw = {"smaps": _score_maps} if _score_maps is not None else {}
            if isinstance(_measured_maps, MeasuredMapStash) and _measured_maps.maps is not None:
                _measured_maps = dataclasses.replace(
                    _measured_maps,
                    maps=maps_to_raw_basis(_measured_maps.maps, self._scoring_unwhitener),
                )
        hr_fakes, input_batch = _scored["pred"], _scored["input"]
        _zf_measurement = _scored["zf"]
        _heldout_for_metrics = {k: _scored[k] * denom_scale for k in _heldout}
        if _gain_proposals is not None:
            _gain_proposals = tuple(
                _scored[k].to(target_batch.device) * denom_scale
                for k in ("gain_first", "gain_second")
            )
        if _guide_proposals is not None:
            _guide_proposals = tuple(
                _scored[k].to(target_batch.device) * denom_scale
                for k in ("guide_first", "guide_null")
            )
        _present = heldout_presence(batch_data, target_batch)
        if _present is not None:
            _heldout_for_metrics["heldout_b_present"] = _present

    hr_fakes_for_metrics = hr_fakes * denom_scale
    target_for_metrics = target_batch * denom_scale
    _reference_maps: torch.Tensor | None = None
    if _reference is not None:
        _reference = dataclasses.replace(_reference, kspace=_reference.kspace * denom_scale)
        # Raw coils, physical units: maps are unit-RSS, so the scale does not enter.
        _reference_maps = estimate_smaps_from_measurement(
            _reference.kspace, config=self.config, log_scaled=False
        )
    # Set on the instance by the held-out test pass (validation.export_kspace); the t=0 probe
    # is not a rung. vars(): a mock host's auto-attribute must not read as an exporter.
    _kspace_exporter = vars(self).get("_test_kspace_exporter")
    if _kspace_exporter is not None and emit_reports and cascade_level is not None:
        feed_kspace_exporter(
            _kspace_exporter,
            prediction=hr_fakes_for_metrics,
            target=target_for_metrics,
            mask=_rung_mask,
            batch_data=batch_data,
            rung=rung_tag(cascade_level, heldout=heldout),
            applied=applied_transforms(
                _scale_source,
                denom_scale,
                batch_data,
                decompressed=_decompress_scored,
                unwhitened=self._scoring_unwhitener is not None,
            ),
        )
    # Same ``denom_scale`` as predictions/targets -- one scale per batch, so
    # the three tensors stay on a common axis. The rendered input is the
    # rung's measurement (what the model was handed), not the loader's
    # fully sampled input, which is the same image at every rung.
    _rendered_input = rendered_validation_input(
        _zf_measurement, input_batch, is_cold_diffusion=is_cold_diffusion
    )
    if _rendered_input is None and not getattr(self, "_warned_no_rung_input", False):
        logger.warning(
            "[DiffusionValidation] no rung measurement was stashed for this "
            "validation batch; the input panel and report-case input are skipped."
        )
        self._warned_no_rung_input = True
    log_inputs = None if _rendered_input is None else _rendered_input * denom_scale
    if _zf_measurement is not None:
        zf_for_metrics = _zf_measurement * denom_scale

    # The f-string's ``.item()`` calls run when the line is built, so the
    # level check has to come first or DEBUG-off still pays two syncs.
    if self.logging_service.logger.isEnabledFor(logging.DEBUG):
        _dbg_means = fuse_to_host(
            [hr_fakes_for_metrics.abs().mean(), target_for_metrics.abs().mean()]
        )
        self.logging_service.log_debug(
            f"Denormalized k-space: pred_mean={_dbg_means[0]:.2f}, target_mean={_dbg_means[1]:.2f}"
        )

    log_preds = hr_fakes_for_metrics
    log_targets = target_for_metrics
    # SSOT: domain inference decides whether predictions / targets need an
    # IFFT before image-domain visualization. ``model.input_type`` is NOT
    # the right signal — a generator with ``input_type: image`` may still
    # output k-space (see src/infrastructure/training/utils/domain_inference.py
    # docstring). The mixin path in metrics_mixin.py already uses this
    # SSOT; the diffusion strategy now follows suit.
    from spectramr.infrastructure.training.utils.domain_inference import (
        needs_ifft_for_visualization,
    )

    _needs_ifft_preds, _needs_ifft_targets = needs_ifft_for_visualization(self.config)
    # ``is_preds_image`` retains its historical name for downstream call
    # sites: True when the prediction tensor is already in image domain
    # (no IFFT needed for display); False when it's k-space.
    is_preds_image = not _needs_ifft_preds
    # ``inputs`` comes off the DATALOADER, so its domain is the *targets*
    # element of the SSOT pair -- not ``is_preds_image``, which describes
    # the MODEL OUTPUT and is recomputed below after
    # ``_apply_metric_transforms``, a transform ``inputs`` never undergoes.
    inputs_are_image = not _needs_ifft_targets

    # Handle complex targets.
    #
    # F5b (2026-05-24 smoke_audit_20260524): mirror the F5a guard
    # (the logger's predictions/targets ``.abs()`` at
    # ``_log_validation_images_to_tensorboard``) at this *upstream*
    # site too. When ``compute_image_metrics`` is on, this
    # ``target_for_metrics`` flows into ``_apply_metric_transforms``
    # (``ifft_magnitude``) and then into ``log_targets`` for the
    # validation mosaic. An unconditional ``.abs()`` on a multi-coil
    # complex k-space target (e.g. ``coil_processing_mode='none'``)
    # phase-strips it to ``|kspace|``; the subsequent ``ifft2c`` of a
    # real (Hermitian) signal is centro-symmetric — the "doubled
    # brain" real-image regression. Only magnitude-convert genuine
    # single-coil complex *image* tensors (``shape[1] <= 2``); leave
    # multi-coil complex for ``ifft_magnitude`` to pair (R, I),
    # per-coil IFFT, and RSS-combine correctly. See
    # TODO/audit/smoke_audit_20260524.md §F5b.
    if torch.is_complex(target_for_metrics):  # noqa: SIM102
        if target_for_metrics.dim() < 4 or target_for_metrics.shape[1] <= 2:
            target_for_metrics = torch.abs(target_for_metrics)

    self.logging_service.log_info(
        f"[Metric Input Shapes] hr_fakes={hr_fakes_for_metrics.shape}, "
        f"target={target_for_metrics.shape}, "
        f"hr_cmplx={torch.is_complex(hr_fakes_for_metrics)}, "
        f"tgt_cmplx={torch.is_complex(target_for_metrics)}"
    )

    hr_fakes_for_metrics, target_for_metrics = TorchIOAdapter.ensure_channel_match(
        hr_fakes_for_metrics, target_for_metrics
    )

    self.logging_service.log_info(
        f"[Metric After Adapter] hr_fakes={hr_fakes_for_metrics.shape}, "
        f"target={target_for_metrics.shape}"
    )
    ctx._decompress_scored = _decompress_scored
    ctx._gain_proposals = _gain_proposals
    ctx._guide_proposals = _guide_proposals
    ctx._heldout_for_metrics = _heldout_for_metrics
    ctx._maps_kw = _maps_kw
    ctx._measured_maps = _measured_maps
    ctx._reference = _reference
    ctx._reference_maps = _reference_maps
    ctx._score_maps = _score_maps
    ctx.hr_fakes_for_metrics = hr_fakes_for_metrics
    ctx.input_batch = input_batch
    ctx.inputs_are_image = inputs_are_image
    ctx.is_preds_image = is_preds_image
    ctx.log_inputs = log_inputs
    ctx.log_preds = log_preds
    ctx.log_targets = log_targets
    ctx.target_for_metrics = target_for_metrics
    ctx.zf_for_metrics = zf_for_metrics
