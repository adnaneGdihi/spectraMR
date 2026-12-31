"""GIRF-Aware Reconstruction (ULF-PR-9 / II.6).

Plan: TODO/backlog_ulf_radiologist_acceptance_roadmap.md §ULF-PR-9.

The strategy now wires through the dedicated
:mod:`spectramr.infrastructure.physics.girf` primitives:

1. :class:`GIRFKernel` — learnable per-axis FIR filter, initialised
   to delta so the untrained filter is a no-op.
2. :func:`apply_girf` — frequency-domain convolution applied to the
   requested gradient waveform (``batch["gradient_waveform"]``).
3. :func:`waveform_to_trajectory` — converts the corrected waveform
   into a corrected k-space trajectory which is forwarded into the
   batch under ``batch["trajectory"]`` so downstream ops (NUFFT)
   automatically pick up the correction.

Loss = parent recon fidelity
     + ``λ_ridge · ‖h − δ‖²``  (Tikhonov ridge toward identity).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.data.batch_types import read_batch_field, with_batch_fields
from spectramr.infrastructure.distributed.owned_modules import OWNED_PARAM_GROUP
from spectramr.infrastructure.physics.girf import (
    GIRFKernel,
    apply_girf,
    waveform_to_trajectory,
)
from spectramr.infrastructure.training.step_io import TrainingStepInput

from .engine import LossTerm
from .engine.parts import with_step_batch
from .engine.terms import Term
from .listed_loss_build import listed_loss
from .owned_param_groups import add_owned_param_group
from .reconstruction import ReconstructionTrainingStrategy

logger = logging.getLogger(__name__)


class GIRFAwareStrategy(ReconstructionTrainingStrategy):
    """Reconstruction with learnable GIRF correction on requested gradients."""

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="girf_aware", workflows=None
    )

    # parallel_compat: The GIRF kernel is a bare group on opt_g, refused under ddp. It is built
    # only when a batch carries gradient_waveform, sized and rebuilt from that batch, so its
    # creation is not a rank-symmetric point at which to wrap it.
    parallel_compat = frozenset({"replicated"})

    n_axes: int = 3
    kernel_size: int = 21
    dt: float = 1e-5

    required_losses: ClassVar[Mapping[str, str]] = {
        "girf_ridge": "kspace_losses",
    }

    @classmethod
    def owned_module_declarations(cls, config: Any) -> tuple[tuple[str, str], ...]:
        return (*super().owned_module_declarations(config), ("_girf", OWNED_PARAM_GROUP))

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._girf: GIRFKernel | None = None

    def _ensure_girf(self, n_axes: int, device: torch.device) -> GIRFKernel:
        if self._girf is None or self._girf.kernel.shape[0] != n_axes:
            self._girf = GIRFKernel(n_axes=n_axes, kernel_size=self.kernel_size).to(device)
            opt = getattr(self.env, "opt_g", None)
            if opt is not None:
                add_owned_param_group(
                    self,
                    opt,
                    {"params": list(self._girf.parameters()), "lr": 1e-4},
                    owner="its GIRF kernel",
                )
        return self._girf

    def _plan_step(
        self, step: TrainingStepInput
    ) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        batch = self._resolve_legacy_batch(step.input_batch, step.extras)
        waveform = read_batch_field(batch, "gradient_waveform")
        if waveform is None:
            raise ValueError(
                "girf_aware requires batch['gradient_waveform']; no data producer emits it, so "
                "the GIRF correction and ridge would be silently skipped."
            )
        if waveform.dim() != 3:
            raise ValueError(
                f"girf_aware expects gradient_waveform [B, n_axes, T]; got {tuple(waveform.shape)}."
            )
        n_axes = waveform.shape[1]
        girf = self._ensure_girf(n_axes, waveform.device)
        corrected = apply_girf(waveform, girf.kernel)
        traj = waveform_to_trajectory(corrected, dt=self.dt)
        patched = with_batch_fields(
            batch, trajectory=traj, corrected_gradient_waveform=corrected
        )
        step, terms = super()._plan_step(with_step_batch(step, patched))
        ridge = Term(
            "loss_girf_ridge", lambda _: listed_loss(self, "girf_ridge")(girf.kernel), "girf_ridge"
        )
        return step, (*terms, ridge)
