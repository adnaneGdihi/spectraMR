"""Constructor body of :class:`EquivariantImagingStrategy`."""

from __future__ import annotations

from typing import Any

from spectramr.infrastructure.physics.group_actions import get_group_action
from spectramr.infrastructure.training.strategies.equivariant_imaging_ops import model_domains
from spectramr.infrastructure.training.strategies.rng_streams import strategy_generator
from spectramr.models.losses.equivariant_recon_loss import EquivariantSSLReconLoss
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.sure_n2self_losses import GSUREKspaceLoss


def config_required_losses(cls: type, settings: Any) -> dict[str, str]:
    """The arm's measurement anchor: the declared entry its weight comes from."""
    del cls
    cfg = getattr(settings.training, "equivariant_imaging", None)
    if cfg is None:
        return {}
    return {anchor_loss(str(cfg.measurement_target), bool(cfg.robust_correction)): "kspace_losses"}


def anchor_loss(measurement_target: str, robust: bool) -> str:
    """The registered loss that anchors the reconstruction to the measurement."""
    if measurement_target == "alternate_repetition":
        return "masked_kspace_l2"
    return "gsure_kspace" if robust else "measurement_consistency"


def configure(self: Any, cfg: Any) -> None:
    self.group_name = str(cfg.group)
    self.alpha = float(cfg.alpha_equivariance)
    self.n_group_samples = int(cfg.n_group_samples)
    self.robust = bool(cfg.robust_correction)
    self.noise_model = str(cfg.noise_model)
    self.n_coils = int(cfg.n_coils)
    self.multicoil_operator = bool(cfg.multicoil_operator)
    self.noise_std = cfg.noise_std_estimate
    self.measurement_target = str(cfg.measurement_target)
    self.anchor_mask = str(cfg.anchor_mask)
    self.anchor_per_selected = str(cfg.anchor_normalization) == "selected"
    self.band_limited_target = str(cfg.equivariance_target) == "band_limited"
    self._consumes_kspace, self._emits_kspace = model_domains(self.config)

    group_kwargs: dict[str, Any] = {}
    if self.group_name == "small_rotation":
        group_kwargs = {"max_angle_deg": float(cfg.max_angle_deg)}
        group_kwargs["num_angles"] = int(cfg.num_angles)
    self._group = get_group_action(self.group_name, **group_kwargs)

    # ``robust_ei`` promises the Jensen/SURE correction (pitfall #9); both keys
    # share one strategy_class, so training_mode tells them apart.
    from spectramr.infrastructure.training.strategy_factory import declared_strategy_key

    training_mode = declared_strategy_key(self.config)
    if training_mode == "robust_ei" and not self.robust:
        raise ValueError(
            "strategy 'robust_ei' requires "
            "training.equivariant_imaging.robust_correction=true; "
            "use 'equivariant_imaging' for the non-robust arm."
        )

    # Robust EI consumes the T1 keystone GSURE risk as its data-consistency
    # term; build it now so a missing noise estimate fails at construction.
    self._gsure: GSUREKspaceLoss | None = None
    if self.robust:
        if self.noise_std is None:
            raise ValueError(
                "equivariant_imaging.robust_correction=true requires "
                "noise_std_estimate (the k-space noise σ); none was set "  # noqa: RUF001
                "(pitfall #15: the knob must be wired)."
            )
        self._gsure = create_loss(
            "gsure_kspace",
            sigma=float(self.noise_std),
            noise_model=self.noise_model,
            n_coils=self.n_coils,
        )

    self._owned_ei_loss: EquivariantSSLReconLoss | None = None
    self._rng = strategy_generator("strategy_split", "ei_group", int(cfg.split_seed))
