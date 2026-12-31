"""Bloch-Bottleneck Multi-Contrast Strategy (Integration plan idea 3).

Plan: TODO/integration_plan_ulf_cheap_fast_mri.md §3.

Encoder → quantitative parameter triple ``(T1, T2, M0)`` → Bloch
SPGR/spin-echo simulator → arbitrary-contrast image.  The bottleneck
*is* the physical parameter space, forcing the encoder to extract a
genuinely quantitative-MRI representation rather than a free latent.

Wired components:

- Quantitative parameter maps come from the parent
  :class:`OneShotMultiParameterStrategy` (already produces T1, T2, PD).
- The forward Bloch decoder is :func:`spgr_signal` /
  :func:`spin_echo_signal` from :mod:`spectramr.models.blocks.spgr_signal`,
  selectable per-batch via ``batch["pulse_family"]``.
- Loss = parent multi-task + L1(decoded synthetic, target_contrast)
  + identity ridge ``‖decode(encode(x), source_TR_TE_FA) − x‖₁``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.blocks.spgr_signal import spgr_signal, spin_echo_signal

from .engine import LossTerm
from .listed_loss_build import pair_term
from .multi_param_mapping_strategy import OneShotMultiParameterStrategy


class BlochBottleneckStrategy(OneShotMultiParameterStrategy):
    """Forced-Bloch bottleneck with arbitrary-contrast decoding."""

    capabilities = replace(
        OneShotMultiParameterStrategy.capabilities, paradigm="bloch_bottleneck", workflows=None
    )


    required_losses: ClassVar[Mapping[str, str]] = {
        "bloch_decoding": "image_losses",
        "bloch_identity": "image_losses",
    }
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"bloch_decoding", "bloch_identity"})

    def _decode(
        self,
        params: dict[str, torch.Tensor],
        seq: dict[str, Any],
    ) -> torch.Tensor:
        family = (seq.get("family") or "spin_echo").lower()
        TR = seq["TR"]
        TE = seq["TE"]
        M0 = params["M0"]
        T1 = params["T1"]
        T2 = params["T2"]
        if family == "spgr":
            alpha = seq.get("alpha_rad", 0.3)
            T2_star = params.get("T2_star", T2)
            return spgr_signal(M0, T1, T2_star, TR, TE, alpha)
        return spin_echo_signal(M0, T1, T2, TR, TE)

    def _plan_step(self, step: TrainingStepInput) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        step, terms = super()._plan_step(step)
        batch = self._resolve_legacy_batch(step.input_batch, step.extras)
        fields = ("predicted_params", "target_contrast", "target_sequence")
        params, target, target_seq = (read_batch_field(batch, name) for name in fields)
        absent = [n for n, v in zip(fields, (params, target, target_seq), strict=True) if v is None]
        if absent:
            raise ValueError(
                f"bloch_bottleneck requires batch fields {absent}; no data producer emits them, "
                "so the decode and identity terms would be silently skipped."
            )

        def decoded(name: str, column: str, seq: Any, contrast: Any) -> LossTerm:
            return pair_term(self, column, name, lambda _: (self._decode(params, seq), contrast))

        terms = (*terms, decoded("bloch_decoding", "loss_bloch_decode", target_seq, target))
        src_seq = read_batch_field(batch, "source_sequence")
        src = read_batch_field(batch, "source_contrast")
        if src is not None and src_seq is not None:
            terms = (*terms, decoded("bloch_identity", "loss_bloch_identity", src_seq, src))
        return step, terms
