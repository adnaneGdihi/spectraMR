"""Training-metric inputs and pre-DC terms of DiffusionTrainingStrategy."""

import logging
from typing import Any

import torch

from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import align_scale_to_batch
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.diffusion.config_reads import resolved_once
from spectramr.infrastructure.training.utils.coil_scoring_basis import (
    stashed_unwhitener,
    to_raw_basis,
)
from spectramr.infrastructure.training.utils.metric_windows import per_sample_squared_error
from spectramr.models.losses.elementary import shared_loss
from spectramr.models.losses.kspace_physics_losses import interleaved_modulus
from spectramr.models.losses.pre_dc_partition import PRE_DC_COLUMNS, pre_dc_weights
from spectramr.models.losses.weights import is_loss_configured

logger = logging.getLogger(__name__)


def _training_metric_inputs(
    self, pred: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Decompress and de-normalise the cold-diffusion training pair, as validation does.

    Without this the train_* metrics graded the SENSE image of log-compressed,
    percentile-normalised k-space, a quantity no val_* column measures. A latent
    arm's pair is decoded to image space (``_decode_latent_metric_pair``). The
    flag is True only for the cold pair, which is then in physical units and is
    scored with :func:`physical_unit_data_range`, as validation scores it.
    """
    latent = getattr(self, "_train_metric_latent", None)
    if latent is not None:
        return (*self._decode_latent_metric_pair(pred, latent), False)
    if not self._is_cold_diffusion():
        return pred, target, False
    from spectramr.infrastructure.training.utils.kspace_view import (
        decompress_scored_against,
        log_scaling_enabled,
    )

    target, scored = decompress_scored_against(
        target,
        {"pred": pred},
        log_scaled=resolved_once(self, "log_scaled", log_scaling_enabled),
        channel_dim=1,
    )
    # Validation's order: decompress, raw coil basis, then the scale.
    unwhitener = stashed_unwhitener(getattr(self, "_train_metric_unwhitener", None), self.config)
    pred, target = to_raw_basis(scored["pred"], unwhitener), to_raw_basis(target, unwhitener)
    scale = getattr(self, "_train_metric_scale", None)
    if scale is not None and self.config.data.processing.enable_kspace_normalization:
        denom = align_scale_to_batch(
            scale, pred.size(0), field="kspace_scale", device=pred.device
        ).to(pred.dtype)
        pred, target = pred * denom, target * denom
    return pred, target, True


def _decode_latent_metric_pair(
    self,
    eps_hat: torch.Tensor,
    latent: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Image-space ``(x0_hat, target)`` for a latent arm's ``(eps_hat, eps)`` pair.

    PSNR/SSIM of latent noise against latent noise reported a healthy 31.9 dB
    while the decoded image was near-black (#186). The latent x0 estimate is
    recovered with the training schedule and decoded by the generator's VAE.
    """
    noisy, timesteps, image_target = latent
    gen = unwrap_model(self.generator_model)
    with torch.no_grad():
        z0 = self.scheduler.predict_x0_from_eps(noisy.detach(), timesteps, eps_hat.detach())
        image = gen.decode_from_latent(z0)
    image_target = image_target.detach().to(image.device)
    if image.shape != image_target.shape:
        if image.numel() != image_target.numel():
            raise ValueError(
                f"Decoded latent x0 {tuple(image.shape)} cannot be scored against the "
                f"image target {tuple(image_target.shape)}."
            )
        image_target = image_target.reshape(image.shape)
    return image, image_target


def _record_timestep_error(self, pair: tuple[torch.Tensor, torch.Tensor], timesteps: Any) -> None:
    """Add this training step's per-sample error to its timestep bin (no host sync).

    Runs before backward, so it holds one extra full-size float32/complex64
    temporary per micro-step (about 8.4 MB for a 4-coil 256x256 batch of 4 in
    complex64; up to two more while an fp16 prediction is upcast). A diagnostic
    never fails a step: an input it cannot bin is skipped with one warning.
    """
    # Grad alone is not training: DPS-style guidance runs validation under enable_grad.
    if not (torch.is_grad_enabled() and unwrap_model(self.generator_model).training):
        return
    pred, target = pair
    reason = None
    if not isinstance(timesteps, torch.Tensor):
        reason = f"timesteps are {type(timesteps).__name__}, not a tensor"
    elif timesteps.is_floating_point() or timesteps.is_complex():
        reason = f"timesteps are {timesteps.dtype}, not integer"
    elif timesteps.numel() != pred.shape[0]:
        reason = f"{timesteps.numel()} timesteps for a batch of {pred.shape[0]}"
    elif pred.shape != target.shape:
        reason = f"prediction {tuple(pred.shape)} vs target {tuple(target.shape)}"
    if reason is not None:
        if not getattr(self, "_timestep_window_skip_warned", False):
            self._timestep_window_skip_warned = True
            logger.warning(
                "[Diffusion] per-timestep error not recorded (%s); its "
                "per_timestep_sqerr_* CSV columns stay NaN.",
                reason,
            )
        return
    with torch.no_grad():
        self._timestep_window.update(per_sample_squared_error(pred, target), timesteps)


def declared_metric_keys(self) -> frozenset[str]:
    """Declare each pre-DC term's column whenever that term is enabled (#1682).

    ``_pre_dc_fidelity_terms`` stamps a column for every term the weight table
    builds -- the active value or the INACTIVE sentinel when the term cannot run --
    and for no other, so the gate below is the producer's own (``_pre_dc_built``)
    and a column is promised exactly when a value will be written to it.

    Why this key in particular matters: it is the only observable of the
    only gradient the terminal (``t = 0``) rung receives. Under
    ``dc_method: hard`` every k-space bin is acquired at ``t = 0``, so hard
    DC replaces the network's proposal everywhere and every POST-DC loss is
    a constant with respect to the weights. Without this column the rung
    trains through one term that nothing records.
    """
    # The table of a missing losses block is empty, which would read as "no column".
    if self.config.losses is None:
        raise AttributeError("config.losses is absent; a diffusion arm declares its losses.")
    keys: set[str] = set(BaseTrainingStrategy.declared_metric_keys(self))
    keys.update(PRE_DC_COLUMNS[n] for n, on in self._pre_dc_built().items() if on)
    fallback = getattr(getattr(self, "loss_computer", None), "_recon_fallback_name", None)
    if fallback is not None:
        keys.add(fallback)
    # The generator records the clamp's binding statistics whenever the clamp is on.
    if self.config.model.model_kwargs.get("output_kspace_clip_ratio") is not None:
        keys.update({"clip_bind_frac", "clip_overshoot_mean"})
    # The DC trust/gain and KAN gate telemetry the step merges at the log cadence.
    gen = getattr(self, "generator_model", None)
    if gen is not None:
        from spectramr.infrastructure.training.kan_telemetry import kan_telemetry_keys

        keys.update(kan_telemetry_keys(unwrap_model(gen)))
    from spectramr.infrastructure.training.kan_telemetry import grad_norm_telemetry_keys

    executor = getattr(self, "step_executor", None)
    keys.update(grad_norm_telemetry_keys(getattr(executor, "amp_policy", None)))
    return frozenset(keys)


def _pre_dc_built(self) -> dict[str, bool]:
    """Whether the weight table builds each pre-DC term: declared, enabled, weight > 0."""
    table = self.loss_computer._weight_table
    return {name: is_loss_configured(table, name) for name in PRE_DC_COLUMNS}


def _pre_dc_fidelity_terms(
    self,
    predicted_output: Any,
    target_for_loss: torch.Tensor,
    mask: torch.Tensor | None = None,
    acquired: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """The raw pre-DC fidelity terms (Experiment-11 DC-blob, L1+), for the stack to weigh.

    The dominant ``complex_l1`` scores the POST-DC output, which soft DC satisfies at the
    sampled bins for free, so the network is never pressed to produce measurement-dependent
    high frequencies itself. These terms score the generator's PRE-DC prediction (the 2nd
    training-mode tuple element) against the target instead. ``pre_dc_kspace`` weighs the
    null band and ``pre_dc_acquired`` the rung's own bins, which under hard DC nothing else
    scores; :func:`~spectramr.models.losses.pre_dc_partition.pre_dc_weights` owns which
    bins each weighs. ``losses.reconstruction.pre_dc_l1_form`` picks ``|Re| + |Im|`` or
    the modulus per complex bin.

    Returns:
        ``(terms, inactive)``: each built term's unweighted L1 keyed by its weight-table
        name, which ``UnifiedDiffusionLossComputer.compute`` stacks once off the table;
        and a 0.0 stamp per column of a built term that cannot run, so the gap shows in
        the CSV instead of vanishing (pitfall #9/#15).
    """
    from spectramr.infrastructure.training.strategies.diffusion.strategy import (
        DiffusionTrainingStrategy,
    )

    built = self._pre_dc_built()
    null_on, rung_on = built["pre_dc_kspace"], built["pre_dc_acquired"]
    if not (null_on or rung_on):
        return {}, {}
    zero = torch.zeros((), device=target_for_loss.device)
    if not (
        isinstance(predicted_output, tuple)
        and len(predicted_output) > 1
        and torch.is_tensor(predicted_output[1])
    ):
        if not getattr(self, "_pre_dc_inactive_warned", False):
            logger.warning(
                "losses.reconstruction.lambda_pre_dc_* are set but the generator did not "
                "expose a pre-DC prediction (expected a (post_dc, pre_dc) tuple in training "
                "mode); the pre-DC fidelity terms are INACTIVE."
            )
            self._pre_dc_inactive_warned = True
        return {}, {PRE_DC_COLUMNS[n]: zero for n, on in built.items() if on}

    pre_dc = predicted_output[1]
    if torch.is_complex(pre_dc):
        # complex [B, C, H, W] -> real-stacked [B, 2C, H, W] (R,I,R,I,...)
        pre_dc = torch.view_as_real(pre_dc).movedim(-1, 2).flatten(1, 2)

    tgt = target_for_loss
    if pre_dc.ndim != tgt.ndim:
        raise ValueError(
            f"pre-DC fidelity: the pre-DC prediction has rank {pre_dc.ndim} "
            f"{tuple(pre_dc.shape)} but the target has rank {tgt.ndim} {tuple(tgt.shape)}; "
            "the declared lambda_pre_dc_* terms cannot be scored."
        )
    if pre_dc.shape[1] != tgt.shape[1]:
        # Scoring the leading channels would compare coil i against a different coil.
        raise ValueError(
            f"pre-DC fidelity: the pre-DC prediction has {pre_dc.shape[1]} channels "
            f"{tuple(pre_dc.shape)} but the target has {tgt.shape[1]} {tuple(tgt.shape)}; "
            "the declared lambda_pre_dc_* terms cannot be scored."
        )
    if pre_dc.shape != tgt.shape:
        raise ValueError(
            f"pre-DC fidelity: pre-DC prediction {tuple(pre_dc.shape)} and target "
            f"{tuple(tgt.shape)} differ in shape; the declared lambda_pre_dc_* terms "
            "cannot be scored."
        )

    if self.config.losses.reconstruction.pre_dc_l1_form == "modulus":
        residual = interleaved_modulus(pre_dc - tgt)
    else:
        residual = torch.abs(pre_dc - tgt)
    support = (
        acquired if acquired is not None else DiffusionTrainingStrategy._written_support_of(tgt)
    )
    w_null, w_rung = pre_dc_weights(mask, residual, support, null_band_on=null_on, rung_on=rung_on)
    terms: dict[str, torch.Tensor] = {}
    inactive: dict[str, torch.Tensor] = {}
    # Broadcast each weight over the channels BEFORE normalising, so the denominator
    # counts every weighted (channel, bin) position.
    for name, w in (("pre_dc_kspace", w_null), ("pre_dc_acquired", w_rung)):
        if w is not None:
            w = w.expand_as(residual)
            terms[name] = shared_loss("weighted_residual_mean")(residual, w)
    if rung_on and w_rung is None:
        inactive[PRE_DC_COLUMNS["pre_dc_acquired"]] = zero
        if not getattr(self, "_pre_dc_acquired_inactive_warned", False):
            logger.warning(
                "losses.reconstruction.lambda_pre_dc_acquired is set but no acquired "
                "support could be resolved for this batch (mask absent or unalignable); "
                "the acquired-band pre-DC term is INACTIVE."
            )
            self._pre_dc_acquired_inactive_warned = True
    return terms, inactive
