"""Residual-ensemble and calibration helpers of DiffusionTrainingStrategy."""

from typing import Any

import torch

from spectramr.config.schemas.residual_sampling import (
    residual_calibrating,
    residual_mode,
    reverse_is_stochastic,
)
from spectramr.core.cascading_validation import resolve_cascade_levels
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.distributed.distributed_training import RankUtility
from spectramr.infrastructure.training.strategies.diffusion.config_reads import (
    noise_sigma_source,
    resolved_once,
)
from spectramr.infrastructure.training.strategies.residual_calibration_pass import (
    CalibrationRung,
    ResidualCalibrationPass,
    calibration_index_of,
)
from spectramr.infrastructure.training.strategies.residual_ensemble_seam import (
    NOISE_STREAM_OFFSET,
    ResidualEnsembleSeam,
    ResidualRung,
    calibration_key_for,
    row_names,
)


def _resolve_residual_ensemble(self, gen: Any, n: int, sigma: object) -> int:
    """The residual half of :meth:`_resolve_validation_ensemble`: N members around one mean.

    The members are read by the k-space sampler judge and the snapshot, not by the image
    ensemble std, so the image-metric requirement does not apply. Stamped once; the
    artifact half of the stamp is added when the seam loads it.
    """
    sampling = self.config.validation.sampling
    try:
        reverse_is_stochastic(sigma, sampling)
    except ValueError as exc:
        raise ConfigurationError(f"on the resolved generator: {exc}") from exc
    seed = getattr(gen, "sampler_seed", None)
    if seed is None:
        raise ConfigurationError(
            f"validation.sampling.residual.mode={sampling.residual.mode!r} seeds member i "
            "at sampler_seed + a (batch, rung, rank) block + i, and the resolved generator "
            f"{type(gen).__name__} carries no sampler_seed."
        )
    if self.ensemble_provenance is None:
        self.ensemble_provenance = {
            "ensemble_samples": n,
            "sampler_seed": seed,
            "seed_offsets": list(range(n)),
            "noise_stream_offset": NOISE_STREAM_OFFSET,
            "residual": {"mode": sampling.residual.mode},
        }
        self.logging_service.log_info(
            f"[Ensemble] validation draws {n} Stage A residual members around ONE "
            f"single-call mean per input (mode={sampling.residual.mode}, sampler_seed="
            f"{seed!r}); the metrics grade the mean, the sampler judge the members."
        )
    return n


def bind_residual_checkpoint(self, checkpoint: str | None, *, validate_only: bool) -> None:
    """Name the checkpoint a residual pass grades; refuse a residual outside validate-only.

    Called by the train pipeline once the resume is resolved. The calibration artifact is
    keyed by the checkpoint's sha256, which changes at every save of a training run.
    """
    sampling = self.config.validation.sampling if self.config.validation else None
    if residual_mode(sampling) == "none" and not residual_calibrating(sampling):
        return
    if not validate_only:
        raise ConfigurationError(
            f"validation.sampling.residual (mode={sampling.residual.mode!r}, calibrate="
            f"{sampling.residual.calibrate}) is a "
            "validate-only pass on one checkpoint (spectramr infer --test-split, or "
            "--validate-only --resume <ckpt>); a training run changes the checkpoint its "
            "calibration is keyed by."
        )
    self.residual_checkpoint = None if checkpoint is None else str(checkpoint)


def _residual_accelerations(self) -> list[float]:
    """Every rung a residual pass draws at: the cascade plus the held-out grid."""
    levels = [float(a) for a in resolve_cascade_levels(self.config.validation)]
    return levels + [float(a) for a in self._held_out_acceleration_points()]


def _draw_residual_members(
    self,
    gen: Any,
    mu: torch.Tensor,
    *,
    measurement: torch.Tensor,
    mask: torch.Tensor,
    input_batch: torch.Tensor,
    gen_kwargs: dict,
    batch_data: Any,
    accel: float | None,
    n_members: int,
    batch_index: int | None,
) -> ResidualRung:
    """The Stage A members around ``mu`` (the one sampler call), through the residual seam."""
    if accel is None:
        raise RuntimeError(
            "validation.sampling.residual draws per rung and needs the rung's acceleration; "
            "only cascading validation passes one."
        )
    if batch_index is None:
        raise RuntimeError(
            "validation.sampling.residual seeds each batch's draw by its batch_idx, and the "
            "validation step was handed none."
        )
    smaps = gen_kwargs.get("smaps")
    noise_sigma = gen_kwargs.get("measurement_noise_sigma")
    if smaps is None or noise_sigma is None:
        raise RuntimeError(
            "validation.sampling.residual needs the batch's coil maps and measured noise "
            f"sigma (maps: {smaps is not None}, sigma: {noise_sigma is not None})."
        )
    process = gen.kspace_process
    coils = mu.shape[1] if torch.is_complex(mu) else mu.shape[1] // 2
    size = (int(mu.shape[-2]), int(mu.shape[-1]))
    seam = self._residual_seam
    if seam is None:
        key = self._residual_key(process, coils, size)
        seam = self._residual_seam = ResidualEnsembleSeam(
            self.config, self.residual_checkpoint, key
        )
        if self.ensemble_provenance is not None:
            self.ensemble_provenance["residual"] = seam.provenance()
        self.logging_service.log_info(f"[Ensemble] residual seam: {seam.provenance()}")
    seam.check_batch(coils, size)
    return seam.draw(
        mu,
        measurement=measurement,
        mask=mask,
        full_kspace=input_batch,
        smaps=smaps,
        noise_sigma=noise_sigma,
        noise_source=resolved_once(self, "noise_sigma_source", noise_sigma_source),
        line_dim=process.line_dim,
        contrast=row_names(batch_data, "contrast", int(mu.shape[0])),
        accel=float(accel),
        seed=int(gen.sampler_seed),
        n_members=n_members,
        batch_index=int(batch_index),
        rank=RankUtility.get_rank(),
        world_size=RankUtility.get_world_size(),
    )


def _residual_key(self, process: Any, coils: int, size: tuple[int, int]) -> Any:
    """The calibration key of this pass: one builder for the draw and the calibration."""
    if self.residual_checkpoint is None:
        raise RuntimeError(
            "validation.sampling.residual grades one checkpoint, and this pass bound "
            "none: run it validate-only with a resume checkpoint."
        )
    return calibration_key_for(
        self.config,
        self.residual_checkpoint,
        horizon=process.num_timesteps,
        mask_family=process.mask_type,
        num_coils=coils,
        matrix_size=size,
        accelerations=self._residual_accelerations(),
    )


def _calibration_support(
    self,
    gen: Any,
    mu: torch.Tensor,
    *,
    measurement: torch.Tensor,
    mask: torch.Tensor,
    input_batch: torch.Tensor,
    gen_kwargs: dict,
    batch_data: Any,
    accel: float | None,
) -> CalibrationRung:
    """The calibration pass's support for one rung around ``mu`` (the one sampler call)."""
    if accel is None:
        raise RuntimeError(
            "validation.sampling.residual.calibrate fits per rung and needs the rung's "
            "acceleration; only cascading validation passes one."
        )
    smaps = gen_kwargs.get("smaps")
    noise_sigma = gen_kwargs.get("measurement_noise_sigma")
    if smaps is None or noise_sigma is None:
        raise RuntimeError(
            "validation.sampling.residual.calibrate needs the batch's coil maps and measured "
            f"noise sigma (maps: {smaps is not None}, sigma: {noise_sigma is not None})."
        )
    process = gen.kspace_process
    coils = mu.shape[1] if torch.is_complex(mu) else mu.shape[1] // 2
    size = (int(mu.shape[-2]), int(mu.shape[-1]))
    if self._calibration_pass is None:
        self._calibration_pass = ResidualCalibrationPass(
            self._residual_key(process, coils, size),
            self.residual_checkpoint,
            calibration_index_of(self.config),
        )
    key = self._calibration_pass.key
    if (coils, size) != (key.num_coils, key.matrix_size):
        raise ValueError(
            f"batch coils/matrix {(coils, size)} differ from the calibration's "
            f"{(key.num_coils, key.matrix_size)}."
        )
    rows = int(mu.shape[0])
    return self._calibration_pass.support(
        measurement=measurement,
        mask=mask,
        full_kspace=input_batch,
        smaps=smaps,
        noise_sigma=noise_sigma,
        line_dim=process.line_dim,
        contrast=row_names(batch_data, "contrast", rows),
        group=row_names(batch_data, "subject_id", rows),
        accel=float(accel),
    )


def finish_residual_calibration(self) -> str | None:
    """Fit and write the artifact of a calibration pass; ``None`` when this pass is not one."""
    sampling = self.config.validation.sampling if self.config.validation else None
    if not residual_calibrating(sampling):
        return None
    if self._calibration_pass is None:
        raise RuntimeError(
            "validation.sampling.residual.calibrate: the pass scored no cascade rung, so "
            "there is nothing to fit (is enable_multistep_cold on?)."
        )
    path = self._calibration_pass.finish()
    self.logging_service.log_info(
        f"[ResidualCalibration] {self._calibration_pass.rows} slice-rungs, grouped by "
        f"subject, fitted and written to {path}"
    )
    return str(path)
