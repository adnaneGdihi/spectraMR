r"""Sparsifying-frame coherence-optimisation training (A-6.5 *SCO-Frame*).

Trains a :class:`~spectramr.models.generators.tight_frame_learner.TightFrameLearner`
(a learnable convolutional sparsifying frame, sparse-coding autoencoder) with a
reconstruction loss PLUS two structural penalties on the learned atoms:

* a **Parseval-tightness** term (always-on, ``lambda_parseval``) so the
  analyse/synthesise pair stays a tight frame (energy-preserving round-trip);
* a **mutual-coherence** term (the A-6.5 **one-knob**, ``lambda_coherence``) whose form is
  ``coherence_penalty``: the default ``smooth_max`` (log-sum-exp over the squared atom Gram
  off-diagonal, sharpness ``coherence_beta``) minimises ``mu`` itself; ``frobenius`` lowers
  the average squared coherence only.

The one-knob ablation (``training.sparse_frame.lambda_coherence`` 0 vs >0) isolates
coherence optimisation from tightness and reconstruction: the oracle is that the
treatment's learned mutual coherence (``val_mutual_coherence``) is lower than the
control's at matched reconstruction. Knobs are read from config (#15); the
resolved values + initial coherence are stamped into provenance.

The coherence term is the registered ``frame_coherence`` loss (a parameter
penalty, wired here via ``frame=`` so it is never inert, #16); tightness is the
model's own ``parseval_penalty()``. Both are terms of the step engine, logged unweighted.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.losses.entry_kwargs import resolve_entry_kwargs
from spectramr.models.losses.registry import create_loss
from spectramr.models.losses.weights import listed_entry_kwargs

from .engine import LossTerm
from .engine.terms import Term
from .reconstruction import ReconstructionTrainingStrategy


class SparseFrameStrategy(ReconstructionTrainingStrategy):
    """Train a learnable sparsifying frame with coherence optimisation (A-6.5)."""

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="sparse_frame", workflows=None
    )

    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"frame_coherence"})
    #: The values are read from ``training.sparse_frame``; a list entry may not set them.
    fixed_loss_kwargs: ClassVar[dict[str, dict[str, Any]]] = {
        "frame_coherence": {
            "penalty": "training.sparse_frame.coherence_penalty",
            "beta": "training.sparse_frame.coherence_beta",
        }
    }

    def _setup_strategy_specific_components(self) -> None:
        super()._setup_strategy_specific_components()
        cfg = getattr(self.config.training, "sparse_frame", None)
        self._lambda_coherence = float(getattr(cfg, "lambda_coherence", 0.0)) if cfg else 0.0
        self._lambda_parseval = float(getattr(cfg, "lambda_parseval", 0.0)) if cfg else 0.0
        penalty = str(getattr(cfg, "coherence_penalty", "smooth_max")) if cfg else "smooth_max"
        beta = float(getattr(cfg, "coherence_beta", 1000.0)) if cfg else 1000.0
        # The loss constructor validates both and raises on an unknown penalty or bad beta.
        self._coherence_loss = create_loss(
            "frame_coherence",
            **resolve_entry_kwargs(
                "frame_coherence",
                listed_entry_kwargs(self.config.losses, "frame_coherence"),
                {"penalty": penalty, "beta": beta},
            ),
        )
        self.sparse_frame_provenance: dict[str, Any] = {
            "lambda_coherence": self._lambda_coherence,
            "lambda_parseval": self._lambda_parseval,
            "coherence_penalty": penalty,
            "coherence_beta": beta,
        }
        gen = getattr(getattr(self, "env", None), "generator", None)
        if hasattr(gen, "atoms"):
            # Constant log(N)/beta the logged smooth-max sits above mu^2 at most.
            n_atoms = int(gen.atoms().shape[0])
            offset = self._coherence_loss.penalty_offset(n_atoms)
            self.sparse_frame_provenance["coherence_offset"] = offset

        if getattr(self, "logging_service", None):
            mu = gen.mutual_coherence() if hasattr(gen, "mutual_coherence") else float("nan")
            self.logging_service.log_info(
                f"[A-6.5 SCO-Frame] resolved knobs {self.sparse_frame_provenance}; "
                f"initial mutual_coherence={mu:.4g}"
            )

    def _plan_step(
        self, step: TrainingStepInput
    ) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        """The two frame penalties, on a step that trains: they read parameters, not the batch."""
        step, terms = super()._plan_step(step)
        if not torch.is_grad_enabled():
            return step, terms
        gen: Any = self.env.generator
        own: list[LossTerm] = []
        if (lam_c := self._lambda_coherence) > 0.0:
            if not hasattr(gen, "atoms"):
                raise ValueError(
                    f"lambda_coherence={lam_c} > 0 but generator {type(gen).__name__} exposes "
                    "no atoms(); the coherence penalty has nothing to act on."
                )
            own.append(
                Term("frame_coherence", lambda _: self._coherence_loss(frame=gen), lam_c)
            )
        if (lam_p := self._lambda_parseval) > 0.0:
            if not hasattr(gen, "parseval_penalty"):
                raise ValueError(
                    f"lambda_parseval={lam_p} > 0 but generator {type(gen).__name__} exposes "
                    "no parseval_penalty(); the tightness penalty has nothing to act on."
                )
            own.append(Term("frame_parseval", lambda _: gen.parseval_penalty(), lam_p))
        return step, (*terms, *own)

    def _validation_witnesses(
        self, input_batch: Any, target_batch: Any, batch_context: Any
    ) -> dict[str, float]:
        """The mutual-coherence witness alongside the usual metrics."""
        gen = getattr(self.env, "generator", None)
        if hasattr(gen, "mutual_coherence"):
            return {"val_mutual_coherence": float(gen.mutual_coherence())}
        return {}
