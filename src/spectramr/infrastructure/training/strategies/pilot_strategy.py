"""PILOT — Physics-Informed Learned Optimal Trajectories (PR-11 / M3).

Continuous-trajectory variant of LOUPE: we learn (k_x, k_y) coordinates
under hardware-feasibility constraints (slew rate, max gradient).

Reference: Weiss et al. "PILOT: Physics-Informed Learned Optimal
Trajectories for Accelerated MRI" (MRM 2021).
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, ClassVar

import torch
from torch import nn

from spectramr.config.schemas.enums import LifecycleStage, Regime, Task
from spectramr.infrastructure.distributed.owned_modules import OWNED_MODULE, OwnedParameter
from spectramr.infrastructure.physics.implementations.nufft_operator import NUFFTOperator
from spectramr.infrastructure.physics.nufft import dispatch as nufft_dispatch
from spectramr.infrastructure.physics.nufft_omega_grad import (
    nufft_adjoint_omega,
    nufft_forward_omega,
)
from spectramr.infrastructure.training.optimizers import supports_schedule_free_modes
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss

from .engine import LossTerm
from .engine.terms import ValueTerm
from .reconstruction import ReconstructionTrainingStrategy

logger = logging.getLogger(__name__)

#: Proton gyromagnetic ratio, Hz/T.
GAMMA_HZ_PER_T = 42.577e6


class PILOTStrategy(ReconstructionTrainingStrategy):
    """Joint trajectory + reconstruction strategy with hardware constraints."""

    # parallel_compat: The trajectory is an owned module, DDP-wrapped and read via call_owned.
    parallel_compat = frozenset({"replicated"})

    #: Declared rather than inherited. Inheriting ``ReconstructionTrainingStrategy``
    #: also inherited its ``{RECONSTRUCTION}`` tag, so the one strategy in the
    #: repo that genuinely *designs an acquisition* never said so — which is why
    #: ``ACQUISITION_DESIGN`` read as a ``Task`` no profile supported. It is
    #: BOTH: PILOT learns the (k_x, k_y) trajectory *and* reconstructs from it,
    #: and dropping RECONSTRUCTION here would un-tag the half that already works.
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="learnable_acquisition",
        workflows=frozenset({Regime.STRUCTURAL}),
        tasks=frozenset({Task.RECONSTRUCTION, Task.ACQUISITION_DESIGN}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    @classmethod
    def standalone_infer_blocker(cls, config: Any) -> str | None:
        return (
            "the model is trained on inputs sampled on the k-space trajectory, and infer would "
            "feed it the fully sampled input; score it through validation or infer --test-split"
        )

    @classmethod
    def owned_module_declarations(cls, config: Any) -> tuple[tuple[str, str], ...]:
        # A frozen trajectory has no gradient to reduce, and DDP raises on a parameterless wrap.
        if not config.acquisition.codesign.enabled:
            return super().owned_module_declarations(config)
        return (*super().owned_module_declarations(config), ("_trajectory", OWNED_MODULE))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._codesign = self.config.acquisition.codesign
        if not self._codesign.enabled:
            logger.warning(
                "PILOTStrategy instantiated but acquisition.codesign.enabled is False — "
                "trajectory will stay frozen at the YAML-declared init."
            )

        self._trajectory: nn.Parameter | None = None
        # ``model.model_kwargs`` is a ``dict[str, Any]`` — getattr() never finds
        # these as attributes, so the historical getattr() form silently ignored
        # any YAML override and always used the defaults (pitfall #15: an
        # exposed knob that is never read). Use dict access, validate, and stamp.
        model_kwargs = self.config.model.model_kwargs or {}
        n_shots = int(model_kwargs.get("num_shots", 16))
        samples_per_shot = int(model_kwargs.get("samples_per_shot", 256))
        if n_shots <= 0:
            raise ValueError(
                f"PILOTStrategy: model.model_kwargs.num_shots must be > 0, got {n_shots}."
            )
        if samples_per_shot <= 0:
            raise ValueError(
                "PILOTStrategy: model.model_kwargs.samples_per_shot must be > 0, "
                f"got {samples_per_shot}."
            )
        # Stamp the resolved knob values into run provenance (pitfall #15).
        self._n_shots = n_shots
        self._samples_per_shot = samples_per_shot
        logger.info(
            "PILOTStrategy trajectory init: num_shots=%d, samples_per_shot=%d (total points=%d)",
            n_shots,
            samples_per_shot,
            n_shots * samples_per_shot,
        )
        # Initial spiral trajectory in (k_x, k_y) space, normalised to [-0.5, 0.5].
        t = torch.linspace(0, 1, samples_per_shot)
        init_traj = []
        for i in range(n_shots):
            phi = 2 * torch.pi * i / n_shots
            r = 0.5 * t
            kx = r * torch.cos(2 * torch.pi * t * 8 + phi)
            ky = r * torch.sin(2 * torch.pi * t * 8 + phi)
            init_traj.append(torch.stack([kx, ky], dim=-1))
        self._trajectory = nn.Parameter(
            torch.cat(init_traj, dim=0).to(self.device), requires_grad=bool(self._codesign.enabled)
        )
        if self._codesign.enabled:
            self.register_owned_module("_trajectory", OwnedParameter(self._trajectory))

        opt = getattr(self.env, "opt_g", None)
        if opt is not None and self._codesign.enabled:
            if supports_schedule_free_modes(opt):
                # Its z iterate keeps leaving the range while the clamp holds only y.
                name = type(getattr(opt, "optimizer", opt)).__name__
                raise ValueError(
                    f"PILOTStrategy: the schedule-free optimizer {name} cannot train a learnable "
                    "trajectory: its averaged weights leave the NUFFT's [-pi, pi] range. Choose "
                    "another optimization.optimizer.type or disable acquisition.codesign."
                )
            lr = self.config.undersampling.adaptive.mask_learning_rate
            opt.add_param_group({"params": [self._trajectory], "lr": lr})
            # Projected after the step, not clamped in the forward, so an edge point keeps a gradient.
            opt.register_step_post_hook(lambda *_: self._project_trajectory())

        # The sampling is a NUFFT on the learned trajectory: a backend that cannot run
        # raises here rather than falling back to Cartesian sampling.
        backend = self.config.data.nufft_backend
        nufft_dispatch.check(backend)
        if self._codesign.enabled and self._codesign.field_of_view_m is None:
            raise ValueError(
                "PILOTStrategy needs acquisition.codesign.field_of_view_m to express the "
                "trajectory in T/m for the hardware-feasibility penalty."
            )
        self._fov_m = self._codesign.field_of_view_m
        self._im_size = tuple(int(v) for v in self.config.data.sampling.patch_size[:2])
        self._nufft = NUFFTOperator(traj=self._omega(), im_size=self._im_size, backend=backend)

    def _project_trajectory(self) -> None:
        """Clamp the trajectory in place to ``[-0.5, 0.5]``, the range the NUFFT accepts."""
        with torch.no_grad():
            self._trajectory.clamp_(-0.5, 0.5)

    def load_strategy_state_dict(
        self, state: dict[str, Any] | None, *, load_optimizer: bool = True
    ) -> None:
        super().load_strategy_state_dict(state, load_optimizer=load_optimizer)
        self._project_trajectory()

    def _omega(self, traj: torch.Tensor | None = None) -> torch.Tensor:
        """The trajectory in torchkbnufft's convention: radians per sample, row coordinate first.

        The trajectory is stored as ``(kx, ky)`` in normalised units ``[-0.5, 0.5]``.
        ``traj`` is the training step's ``call_owned`` output; it defaults to the parameter.
        """
        assert self._trajectory is not None
        return (2 * torch.pi * (self._trajectory if traj is None else traj)).flip(-1).T

    def _dcf(self) -> torch.Tensor:
        """k-space area of each sample in units of the Cartesian cell, shape ``(1, 1, N)``.

        A shot's radius grows linearly in time, so a disk of radius 1/2 is sampled with density
        ``N / (pi * r)`` and each sample stands for ``pi * r * H * W / N`` Cartesian cells. The
        radius floor is the share of the centre cell each shot's ``r = 0`` sample owns; a larger
        one over-weights the centre and blurs the input.
        """
        assert self._trajectory is not None
        h, w = self._im_size
        floor = 1.0 / (16 * self._samples_per_shot)
        radius = self._trajectory.detach().norm(dim=-1).clamp_min(floor)
        return (torch.pi * h * w / radius.numel() * radius).reshape(1, 1, -1)

    def _needs_kspace_adjoint(self, batch_context: dict[str, Any]) -> bool:
        """Never: the arm's ``pre_model`` chain is the adjoint, and the trajectory samples its image.

        The image-domain registration would otherwise ``ifft2c`` the context's
        fully sampled ``measured_kspace`` and hand the backbone an unsampled image.
        """
        return False

    def _sampled_input(
        self, input_batch: torch.Tensor, traj: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Image-domain input the UNet sees: the image sampled on the learned trajectory.

        ``input_batch`` is the pre_model image, real-interleaved ``[B, 2C, H, W]``.
        The NUFFT forward and the DCF-weighted adjoint are scaled by ``sqrt(H*W)`` so
        that a Cartesian trajectory with unit DCF returns the image (tkbn is unnormalised).
        """
        if input_batch.ndim != 4 or input_batch.shape[1] % 2:
            raise ValueError(
                f"PILOT expects a real-interleaved image [B, 2C, H, W], got {tuple(input_batch.shape)}."
            )
        b, c2, h, w = input_batch.shape
        image = torch.complex(input_batch[:, 0::2], input_batch[:, 1::2])
        omega = self._omega(traj)
        scale = (h * w) ** 0.5
        samples = nufft_forward_omega(self._nufft, image, omega, 1.0 / scale)
        adjoint = nufft_adjoint_omega(
            self._nufft, samples * self._dcf(), omega, 1.0 / scale, (h, w)
        )
        return torch.stack([adjoint.real, adjoint.imag], dim=2).reshape(b, c2, h, w)

    def _feasibility_penalty(self, traj: torch.Tensor | None = None) -> torch.Tensor:
        """Slew-rate + gradient-amplitude + acoustic-comfort penalty, in physical units.

        The trajectory is converted to cycles per metre (``k_norm * matrix / FOV``),
        differentiated into gradient (T/m) and slew (T/m/s), and each overshoot is
        taken relative to its limit so the weight does not depend on the hardware.
        Weiss 2021 Eq. 8, with the acoustic-comfort term (Eq. 12) on the slew spectrum.
        """
        traj = self._trajectory if traj is None else traj
        if traj is None or self._samples_per_shot < 3:
            return torch.tensor(0.0, device=self.device)

        # Differences run within each shot only: a flat diff would join one shot's
        # last sample to the next shot's first and invent a boundary spike.
        traj = traj.reshape(self._n_shots, self._samples_per_shot, 2)
        cycles_per_m = traj * (self._im_size[0] / self._fov_m)

        constraints = self._codesign.constraints
        dt = constraints.gradient_dwell_us * 1e-6
        grad = torch.diff(cycles_per_m, dim=1) / (GAMMA_HZ_PER_T * dt)
        slew = torch.diff(grad, dim=1) / dt

        gmax = constraints.gradient_max_mT_per_m / 1000.0
        smax = constraints.slew_rate_max_T_per_m_per_s
        # rfft on the real slew waveform along the samples axis; a spectral op, exempt from fft2c (physics.md).
        slew_fft = torch.fft.rfft(slew / smax, dim=1) if slew.shape[1] >= 8 else None
        feas = shared_loss("trajectory_feasibility_overshoot")(
            grad, slew, grad_max=gmax, slew_max=smax, slew_spectrum=slew_fft
        )
        return feas * self._codesign.feasibility_lambda

    def _plan_step(
        self, step: TrainingStepInput
    ) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        # The UNet input is the image sampled on the learned trajectory, so the data
        # term reaches the trajectory through the NUFFT (nufft_omega_grad) as well as
        # the feasibility penalty. Both read one call_owned output, one DDP forward.
        traj = self.call_owned("_trajectory") if self._codesign.enabled else self._trajectory
        step, terms = super()._plan_step(
            replace(step, input_batch=self._sampled_input(step.input_batch, traj))
        )
        if not self._codesign.enabled:
            return step, terms
        feasibility = ValueTerm(
            "loss_gradient_feasibility", lambda _: self._feasibility_penalty(traj)
        )
        return step, (*terms, feasibility)

    def undersampled_input(
        self, input_batch: torch.Tensor, batch_context: dict[str, Any]
    ) -> torch.Tensor:
        """Validation measures the same sampled input the training loss sees."""
        return self._sampled_input(input_batch)
