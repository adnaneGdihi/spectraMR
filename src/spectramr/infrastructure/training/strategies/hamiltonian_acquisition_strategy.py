r"""Hamiltonian-NODE acquisition-learning training strategy (B-4 / Bundle P7).

Jointly optimises a learnable k-space trajectory (the potential :math:`V_\theta`
inside :class:`HamiltonianTrajectoryGenerator`) against a reconstruction-fidelity
objective, subject to two physics penalties:

* :class:`HamiltonianEnergyConservationLoss` — keeps the symplectic integration
  energy-faithful;
* :class:`GradientHardwareComplianceLoss` — soft-penalises gradient-amplitude /
  slew-rate violations.

Reconstruction-fidelity surrogate (documented simplification)
-------------------------------------------------------------
The full P7 arm trains a *second* reconstruction network on data acquired along
the generated trajectory with a NUFFT (the plan's §"New strategy file"). To keep
this component self-contained, runnable, and free of a second registered model
or a NUFFT dependency, the strategy uses a **differentiable Cartesian-coverage
surrogate**:

1. the continuous trajectory ``k(t) ∈ [-0.5, 0.5]^d`` is soft-rasterised onto
   the target's Cartesian k-space grid with a Gaussian kernel, yielding a
   differentiable sampling density ``W in [0, 1]^{HxW}``;
2. the target k-space is masked by ``W`` (``y_acq = W ⊙ F x``), inverse-FFT'd,
   and its magnitude compared to the target image with the configured image
   losses.

The gradient of this fidelity term flows through ``W`` back to the trajectory
and hence to :math:`V_\theta`, so the potential learns to place samples where
the target has energy — a faithful, if reduced, stand-in for the full
joint-recon objective. Swapping in a learned recon net + NUFFT is a drop-in
replacement at step 7 below and does not change the loss bookkeeping.

All trajectory parameters live in ``self.generator_model`` (the registered
``hamiltonian_trajectory_generator``), so the base optimizer already updates
them — no extra ``param_group`` wiring is needed.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.config.schemas.training.hamiltonian_acquisition import (
    HamiltonianAcquisitionConfig,
)
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.builders.leaf.adapter_builders import apply_pre_loss_target
from spectramr.infrastructure.physics.fft_ops import centred_freqs, fft2c, ifft2c
from spectramr.infrastructure.training.loop_state import resolve_loop_iteration
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.mixins.kspace import KspaceMixin
from spectramr.infrastructure.training.strategies.mixins.reconstruction import (
    ReconstructionMixin,
)
from spectramr.infrastructure.training.strategies.mixins.utils import interleave_complex_channels
from spectramr.infrastructure.training.strategies.virtual_fiducial_strategy import (
    bind_builder_losses,
    declared_domain_losses,
)
from spectramr.infrastructure.training.utils.metric_data_range import registered_psnr

# Importing the acquisition losses here triggers their ``@register_loss``
# decorators so ``create_loss("hamiltonian_energy_conservation")`` /
# ``create_loss("gradient_hardware_compliance")`` resolve whenever this strategy
# is importable (the strategy is the consumer, so it owns the registration
# wiring). The model is likewise imported so its ``@register_model`` fires.
from spectramr.models.acquisition.hamiltonian_trajectory_generator import (  # noqa: F401
    HamiltonianTrajectoryGenerator,
)
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.acquisition_losses import (  # noqa: F401
    GradientHardwareComplianceLoss,
    HamiltonianEnergyConservationLoss,
)
from spectramr.models.losses.computers.base import LossOutput
from spectramr.models.losses.registry import create_loss

from .engine import LossInputs, LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, ObjectiveComputer
from .engine.protocols import DeclaredLossComputer
from .engine.terms import Term

logger = logging.getLogger(__name__)


class HamiltonianAcquisitionStrategy(
    InlineObjectiveMixin, BaseTrainingStrategy, KspaceMixin, ReconstructionMixin
):
    """Joint trajectory-potential + reconstruction-surrogate training strategy."""

    validation_skips_input_preparation = (
        "the model has no image input: it emits the trajectory"
    )

    capabilities = StrategyCapabilities(
        paradigm="hamiltonian_acquisition",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_requires: ClassVar[str | None] = (
        "Its generator emits a k-space trajectory and takes no image."
    )

    # #183: the training step never scores train_* metrics; declare none.
    reports_train_metrics = False

    def __init__(
        self,
        env: Any,
        device: torch.device | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(env=env, device=device, **kwargs)
        # No second ``self._setup_strategy_specific_components()``: the base __init__
        # already runs it, and it is not idempotent once it adds optimizer param groups.

    # ------------------------------------------------------------------
    def _coerce_config(self) -> HamiltonianAcquisitionConfig:
        """Coerce the raw ``training.hamiltonian_acquisition`` block to a typed model.

        Mirrors ``TTOTrainingStrategy.setup()``: the base schema tolerates the
        block as an extra field, and the strategy gives it a typed, validated
        face here so attribute access downstream is safe.
        """
        raw = getattr(self.config.training, "hamiltonian_acquisition", None)
        if raw is None:
            raise ValueError(
                "[HamiltonianAcquisitionStrategy] Missing "
                "training.hamiltonian_acquisition block — required to configure "
                "the potential, integrator, hardware bounds and loss weights."
            )
        if isinstance(raw, HamiltonianAcquisitionConfig):
            return raw
        if hasattr(raw, "model_dump"):
            raw = raw.model_dump()
        elif not isinstance(raw, dict):
            raw = dict(raw)
        return HamiltonianAcquisitionConfig.model_validate(raw)

    def _assert_model_kwargs_consistent(self) -> None:
        """Refuse a divergent-truth config (pitfall #15).

        The trajectory model is built from ``model.model_kwargs`` (its SSOT),
        while the strategy reads physics / loss-weight knobs from
        ``training.hamiltonian_acquisition``. Several model-architecture fields
        are duplicated across the two blocks (potential arch/dims/layers,
        integrator, dt, T_total, shots, samples) — editing one and not the other
        would silently desync the *built model* from the *configured
        acquisition*. Require the overlapping fields to match so the duplication
        can never diverge unnoticed (this is why a blind schema trim is unsafe:
        the training block legitimately carries these for human readability —
        they must simply agree with model_kwargs).
        """
        mk = getattr(self.config.model, "model_kwargs", None) or {}
        shared = (
            "potential_arch",
            "potential_hidden_dim",
            "potential_num_layers",
            "integrator",
            "dt_seconds",
            "T_total_seconds",
            "num_shots",
            "samples_per_shot",
        )
        mismatches = [
            f"{f}: training={getattr(self.ham_cfg, f, None)!r} vs model_kwargs={mk[f]!r}"
            for f in shared
            if f in mk and mk[f] != getattr(self.ham_cfg, f, None)
        ]
        if mismatches:
            raise ValueError(
                "[HamiltonianAcquisitionStrategy] training.hamiltonian_acquisition "
                "disagrees with model.model_kwargs on model-architecture fields "
                "(the model is built from model_kwargs; divergent copies would "
                "silently desync the model from the configured acquisition): "
                + "; ".join(mismatches)
            )

    def _matrix_size(self) -> int:
        """In-plane grid size N for the loss's cycles/pixel -> physical conversion (#2276)."""
        sampling = getattr(self.config.data, "sampling", None)
        patch = getattr(sampling, "patch_size", None)
        in_plane = tuple(patch[:2]) if isinstance(patch, (list, tuple)) else ()
        if len(in_plane) != 2 or in_plane[0] != in_plane[1] or int(in_plane[0]) <= 0:
            raise ValueError(
                f"[HamiltonianAcquisitionStrategy] data.sampling.patch_size={patch!r}; the "
                "gradient hardware loss needs one positive in-plane matrix size N "
                "(square grid) to convert cycles/pixel to physical gradient units."
            )
        return int(in_plane[0])

    def _setup_strategy_specific_components(self) -> None:
        us = getattr(self.config, "undersampling", None)
        if us is not None and not us.declares_no_acceleration:
            raise ValueError(
                "HamiltonianAcquisitionStrategy trains from the fully sampled target and applies its own learned "
                "trajectory; undersampling.base_acceleration/max_acceleration must both be 1.0 "
                "(the loader would otherwise mask an input this strategy never reads)."
            )
        self.ham_cfg = self._coerce_config()
        self._assert_model_kwargs_consistent()

        # Physics losses (registered domain="physics").
        self.loss_energy = create_loss(
            "hamiltonian_energy_conservation", epsilon=self.ham_cfg.energy_epsilon
        ).to(self.device)
        self.loss_hardware = create_loss(
            "gradient_hardware_compliance",
            g_max_mT_per_m=self.ham_cfg.G_max_mT_per_m,
            s_max_T_per_m_per_s=self.ham_cfg.S_max_T_per_m_per_s,
            dt_seconds=self.ham_cfg.dt_seconds,
            gamma_hz_per_t=self.ham_cfg.gamma_hz_per_t,
            fov_m=self.ham_cfg.fov_m,
            matrix_size=self._matrix_size(),
        ).to(self.device)

        # Image/complex losses (built by LossBuilder, bound from env.losses on the first
        # step) all score the magnitude of the coverage-reconstructed target, so a
        # k-space entry has no tensor to act on and is refused rather than dropped.
        owner = type(self).__name__
        if declared_domain_losses(self.config, ("kspace",), owner):
            raise ConfigurationError(
                f"{owner} scores a real magnitude surrogate and has no k-space prediction; "
                "move losses.kspace_losses entries to image_losses or remove them."
            )
        self._recon_entries = declared_domain_losses(self.config, ("image", "complex"), owner)
        self._bound_losses: list[tuple[str, torch.nn.Module, str]] | None = None
        if not self._recon_entries:
            # No silent L2 fallback (CLAUDE.md #9).
            raise ValueError(
                "[HamiltonianAcquisitionStrategy] No enabled reconstruction losses "
                "found under losses.{image,complex}_losses. Declare at least one "
                "(e.g. l1) — refusing an implicit L2 fallback."
            )

        logger.info(
            "[HamiltonianAcquisitionStrategy] potential=%s/%s integrator=%s "
            "G_max=%.1f mT/m S_max=%.1f T/m/s λ_energy=%.3g λ_hw=%.3g "
            "energy_epsilon=%g recon_losses=%s",
            self.ham_cfg.potential_arch,
            self.ham_cfg.potential_num_layers,
            self.ham_cfg.integrator,
            self.ham_cfg.G_max_mT_per_m,
            self.ham_cfg.S_max_T_per_m_per_s,
            self.ham_cfg.energy_conservation_weight,
            self.ham_cfg.hardware_penalty_weight,
            self.loss_energy.epsilon,
            [n for n, _ in self._recon_entries],
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _to_image_magnitude(batch: torch.Tensor) -> torch.Tensor:
        """Reduce an arbitrary input batch to a single-channel magnitude image.

        Handles 5D TorchIO volumes (middle slice), complex tensors, and
        real-stacked / multi-coil channel layouts → ``[B, 1, H, W]`` real.
        """
        if batch.ndim == 5:
            batch = batch[..., batch.shape[-1] // 2]
        if torch.is_complex(batch):
            mag = batch.abs()
        else:
            c = batch.shape[1]
            if c == 1:
                mag = batch.abs()
            elif c % 2 == 0:
                re = batch[:, 0::2]
                im = batch[:, 1::2]
                mag = torch.sqrt((re**2 + im**2).clamp_min(1e-12).sum(dim=1, keepdim=True))
            else:
                mag = torch.sqrt((batch**2).sum(dim=1, keepdim=True).clamp_min(1e-12))
        if mag.ndim == 3:
            mag = mag.unsqueeze(1)
        # Collapse any residual channel dim to 1 (mean) for the surrogate.
        if mag.shape[1] != 1:
            mag = mag.mean(dim=1, keepdim=True)
        return mag

    def _coverage_weight(self, k_traj: torch.Tensor, h: int, w: int) -> torch.Tensor:
        r"""Soft-rasterise a trajectory to a differentiable Cartesian density.

        Each trajectory sample ``k ∈ [-0.5, 0.5]^2`` contributes a Gaussian bump
        on the ``HxW`` grid; the per-pixel max over samples gives a coverage
        weight in ``[0, 1]`` that is differentiable w.r.t. the sample positions
        (hence w.r.t. :math:`V_\theta`).

        Args:
            k_traj: Trajectory positions ``[S, T+1, d]`` (``d >= 2``; only the
                first two axes are used for the 2-D grid).
            h: Grid height. w: Grid width.

        Returns:
            Coverage weight ``[1, 1, H, W]``.
        """
        device = k_traj.device
        # Flatten all shots/steps into a single sample set.
        pts = k_traj[..., :2].reshape(-1, 2)  # [N, 2]
        gy = centred_freqs(h, device, k_traj.dtype)
        gx = centred_freqs(w, device, k_traj.dtype)
        grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")  # [H, W]
        grid = torch.stack([grid_y, grid_x], dim=-1).reshape(-1, 2)  # [H*W, 2]

        # Kernel width ~ one grid cell so coverage is local but smooth.
        sigma = 1.0 / float(max(h, w))
        # Squared distances [H*W, N] — chunk over samples to bound memory.
        # bump = exp(-||grid - pt||^2 / (2 sigma^2)); take max over samples.
        inv = 1.0 / (2.0 * sigma * sigma)
        cov = torch.zeros(grid.shape[0], device=device, dtype=k_traj.dtype)
        chunk = 4096
        for start in range(0, pts.shape[0], chunk):
            p = pts[start : start + chunk]  # [n, 2]
            d2 = (grid[:, None, :] - p[None, :, :]).pow(2).sum(-1)  # [H*W, n]
            cov = torch.maximum(cov, torch.exp(-d2 * inv).amax(dim=1))
        return cov.reshape(1, 1, h, w)

    # ------------------------------------------------------------------
    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        return PreparedInputs(step.target_batch)  # the generator takes no image

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        """Integrate the trajectory from the learnable V_theta."""
        traj = self.generator_model(return_energy=True)
        return Prediction(traj["k"], intermediates=[traj])

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        """The reconstruction-fidelity surrogate (documented simplification)."""
        k_traj = prediction.output  # [S, T+1, d]
        target_img = self._to_image_magnitude(prepared.model_input)  # [B,1,H,W]
        h, w = target_img.shape[-2], target_img.shape[-1]
        weight = self._coverage_weight(k_traj, h, w)  # [1,1,H,W]

        target_k = fft2c(target_img.to(torch.complex64))
        recon = ifft2c(target_k * weight.to(target_k.dtype)).abs()  # [B,1,H,W]

        # Normalise both to a common peak for stable image losses.
        peak = target_img.amax().clamp_min(1e-8)
        return LossInputs(pred=recon / peak, target=target_img / peak)

    def _step_computer(
        self, terms: tuple[LossTerm, ...]
    ) -> tuple[DeclaredLossComputer, dict[str, Any]]:
        return ObjectiveComputer(self, self._score_declared), {}

    def _score_declared(self, pred: torch.Tensor, target: torch.Tensor, **_: Any) -> LossOutput:
        """The declared image/complex losses on the surrogate, at their live weights."""
        if self._bound_losses is None:
            self._bound_losses = bind_builder_losses(
                getattr(self.env, "losses", None), self._recon_entries, type(self).__name__
            )
        iteration = resolve_loop_iteration(self)
        total = torch.zeros((), device=self.device)
        components: dict[str, torch.Tensor] = {}
        for name, fn, _domain in self._bound_losses:
            wgt = self._get_loss_weight(name, iteration=iteration)
            val = fn(pred, target)
            total = total + wgt * val
            components[f"loss_{name}"] = val.detach()
        return LossOutput(total=total, components=components)

    def _own_terms(self) -> tuple[LossTerm, ...]:
        """The two physics penalties on the integrated trajectory."""

        def physics(loss: Any) -> Any:
            return lambda ctx: loss(ctx.prediction.intermediates[0])

        return (
            Term(
                "loss_hamiltonian_energy_conservation",
                physics(self.loss_energy),
                self.ham_cfg.energy_conservation_weight,
            ),
            Term(
                "loss_gradient_hardware_compliance",
                physics(self.loss_hardware),
                self.ham_cfg.hardware_penalty_weight,
            ),
        )

    # ------------------------------------------------------------------
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validate: recompute the surrogate recon and report PSNR + diagnostics."""
        # base.train_step hands the loss the chained target; validation scores the same tensor.
        target_batch = interleave_complex_channels(
            apply_pre_loss_target(getattr(self, "adapter_chains", None) or {}, target_batch)
        )
        with torch.no_grad():
            # #1190: calling ``_compute_losses_impl`` directly bypasses the
            # ``_compute_losses`` wrapper that emits the ``model_output``
            # snapshot, so arm it here. ``snapshot_source("val")`` is the OUTER
            # manager so the phase is still "val" when the emit runs on exit --
            # without it the record would claim the training data chain.
            #
            # Note what ``model_output`` means for THIS paradigm: the generator
            # is a trajectory model invoked as ``generator_model(return_energy=
            # True)``, so the captured tensor is the k-space trajectory, not an
            # image. ``_first_tensor`` takes ``traj["k"]`` (first tensor value in
            # the returned dict). That is the honest record of what this model
            # emits; the ``input``/``target`` rows stay the image batch.
            with (
                self.snapshot_source("val"),
                self._capture_model_output(
                    module=self.generator_model,
                    input_batch=target_batch,
                    target_batch=target_batch,
                    step=int(kwargs.get("batch_idx", 0) or 0),
                    batch=batch_data,
                ),
            ):
                losses = self._compute_losses_impl(target_batch, target_batch, epoch=0)

            traj = self.generator_model(return_energy=True)
            k_traj = traj["k"]
            target_img = self._to_image_magnitude(target_batch)
            h, w = target_img.shape[-2], target_img.shape[-1]
            weight = self._coverage_weight(k_traj, h, w)
            target_k = fft2c(target_img.to(torch.complex64))
            recon = ifft2c(target_k * weight.to(target_k.dtype)).abs()

            peak = target_img.amax().clamp_min(1e-8)
            recon_n = recon / peak
            target_n = target_img / peak
            psnr = registered_psnr(self.config, recon_n, target_n, default_range=1.0)

            # k-space coverage fraction as a trajectory-efficiency proxy.
            coverage = (weight > 0.5).float().mean()

            self._last_visual_pred = recon_n.detach().cpu()
            self._last_visual_target = target_n.detach().cpu()

        result = {k: float(v) for k, v in losses.items() if isinstance(v, torch.Tensor)}
        result["val_psnr"] = float(psnr)
        result["val_kspace_coverage"] = float(coverage)

        computer = getattr(self, "validation_metrics_computer", None)
        if computer is not None:
            result.update({k: float(v) for k, v in computer.compute(recon_n, target_n).items()})
        return result


__all__ = ["HamiltonianAcquisitionStrategy"]
