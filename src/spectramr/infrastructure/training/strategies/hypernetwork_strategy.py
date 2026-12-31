r"""LCAH -- acquisition-hypernetwork training with a Lipschitz certificate (M3).

Trains :class:`~spectramr.models.encoders.lcah_encoder.LCAHEncoder`, whose
hypernetwork :math:`h_\psi` maps the continuous acquisition vector
:math:`\boldsymbol\varphi=(\mathrm{TE},\mathrm{TR},\mathrm{TI},\alpha,B_0)` to FiLM
modulation for a spectral-normalised target :math:`f_\theta`.

The scientific content is the *certificate*: with both networks spectral-normalised
the per-pixel RMS drift obeys
:math:`\mathrm{rms}(\Delta f) \le L(R)\|\Delta\varphi\|` for images of RMS at most
:math:`R`, and the certified radius at an unseen :math:`\varphi` is reported at
validation for the images graded there.

``lipschitz_weight > 0`` adds a hinge penalty on the empirical product of the
weight norms above ``lipschitz_target``, which tightens the certificate at a
small fidelity cost. It is off by default: the certificate is *valid* either way,
only looser.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.hypernetwork_loss import (
    _batched,
    acquisition_vector,
    lipschitz_budget,
    require_block_matches_model,
    require_finite_acquisition,
)
from spectramr.models.blocks.spectral_lipschitz import extrapolation_radius

from .engine import LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin, mapping_batch
from .engine.terms import Term, graded_loss
from .mixins.reconstruction import _as_aux_mapping
from .reconstruction import ReconstructionTrainingStrategy

logger = logging.getLogger(__name__)


class AcquisitionHypernetworkStrategy(InlineObjectiveMixin, ReconstructionTrainingStrategy):
    """Train a Lipschitz-certified acquisition hypernetwork (LCAH, M3)."""

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="acq_hypernetwork", workflows=None
    )
    #: The L1 is a term of this class; the fold folds every other entry.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    folds_image_losses: ClassVar[bool | None] = True
    #: The certified radius is measured against the training support only.
    validation_restored_state: ClassVar[tuple[str, ...]] = ("_lcah_train_phi",)

    #: Largest per-image RMS graded so far in the current validation step.
    _lcah_input_rms: torch.Tensor | None = None

    def _setup_strategy_specific_components(self) -> None:
        """Bind the ``training.acq_hypernetwork`` block onto the strategy."""
        self._verify_strategy_config()
        if getattr(self, "logging_service", None):
            self._log_config_features(self.logging_service)
        cfg = getattr(self.config.training, "acq_hypernetwork", None)
        if cfg is None:
            raise ValueError(
                "AcquisitionHypernetworkStrategy requires a "
                "`training.acq_hypernetwork` config block (schema "
                "AcqHypernetworkConfig). Declare it in the arm YAML."
            )
        model_cfg = getattr(self.config, "model", None)
        generator = getattr(getattr(self, "env", None), "generator", None)
        built_layers = getattr(generator, "hyper_layers", None)
        if built_layers is None:
            # Before the generator exists, the declared kwargs are what it will be built from.
            built_layers = (getattr(model_cfg, "model_kwargs", None) or {}).get("hyper_layers", 2)
        require_block_matches_model(cfg, built_layers, getattr(model_cfg, "model_type", None))
        self._lcah_acquisition_key = str(getattr(cfg, "acquisition_key", "acquisition"))
        # losses.l1 and the block's lambda_l1 must agree when both declare it; read live per step.
        self._lcah_block_lambda_l1 = float(getattr(cfg, "lambda_l1", 1.0))
        self._lcah_lipschitz_weight = float(getattr(cfg, "lipschitz_weight", 0.0))
        self._lcah_lipschitz_target = getattr(cfg, "lipschitz_target", None)
        if self._lcah_lipschitz_weight > 0.0 and self._lcah_lipschitz_target is None:
            raise ValueError(
                "training.acq_hypernetwork.lipschitz_weight > 0 needs lipschitz_target; "
                "without it the budget penalty would silently not run."
            )
        self._lcah_report_radius = bool(getattr(cfg, "report_certified_radius", True))
        self._lcah_train_phi: list[torch.Tensor] = []

    def _own_terms(self) -> tuple[LossTerm, ...]:
        l1_weight = self._live_or_static_weight("l1", self._lcah_block_lambda_l1)
        own: list[LossTerm] = [Term("loss_l1", graded_loss("l1"), l1_weight)]
        weight, target = self._lcah_lipschitz_weight, self._lcah_lipschitz_target
        if weight > 0.0:
            assert target is not None  # setup raises otherwise
            own.append(
                Term(
                    "loss_lipschitz_budget",
                    lambda ctx: lipschitz_budget(self.env.generator, ctx.graded.pred, target),
                    weight,
                )
            )
        return tuple(own)

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        batch = mapping_batch(self, step)
        phi = acquisition_vector(batch, self._lcah_acquisition_key)
        if not getattr(self, "_lcah_phi_checked", False):
            # Once, not per step: the check is a host sync (perf rule 9).
            require_finite_acquisition(phi)
            self._lcah_phi_checked = True
        # The base step hands the pre_model-adapted tensors as input/target_batch;
        # the raw batch carries only the acquisition vector, so the model trains on
        # the same input validation grades.
        x, y = step.input_batch, step.target_batch
        if not (isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)):
            x, y = batch["input"], batch["target"]
        return PreparedInputs(
            model_input=x,
            forward_kwargs={"phi": _batched(phi, x)},
            batch_context={"target": y, "acquisition": phi},
        )

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        pred = self.env.generator(prepared.model_input, prepared.forward_kwargs["phi"])
        # Remember the training acquisition vectors so validation can report the
        # certified radius against the actual training support. Detached and kept
        # on-device: no `.cpu()`/`.item()` in the training loop (perf rule 9).
        if self._lcah_report_radius:
            phi = prepared.batch_context["acquisition"]
            self._lcah_train_phi.append(phi.detach().reshape(-1, phi.shape[-1]))
        return Prediction(output=pred)

    def certified_radius_for(self, phi: torch.Tensor, input_rms: float) -> torch.Tensor:
        r"""Certified drift radius :math:`L(R)\min_i\|\varphi-\varphi_i\|` at ``phi``.

        Args:
            phi: Query acquisition vector ``[acq_dim]``.
            input_rms: Bound :math:`R` on the per-pixel RMS of the images covered.

        Returns:
            The certified worst-case prediction drift; zero at a training point.

        Raises:
            RuntimeError: when no training acquisition vectors have been seen, or
                the bound model does not expose the certificate API.
        """
        if not self._lcah_train_phi:
            raise RuntimeError(
                "No training acquisition vectors recorded; run at least one "
                "training step before requesting a certified radius."
            )
        model = self.env.generator
        if not hasattr(model, "certified_radius"):
            raise RuntimeError(
                f"Model {type(model).__name__} exposes no `certified_radius`; "
                "the LCAH certificate needs a spectral-normalised hypernetwork "
                "(model: lcah_encoder)."
            )
        support = self._collapse_support()
        return model.certified_radius(phi.to(support.device), support, input_rms)

    def _collapse_support(self) -> torch.Tensor:
        """The distinct training protocols; storing them back keeps the buffer bounded."""
        support = torch.unique(torch.cat(self._lcah_train_phi, dim=0), dim=0)
        self._lcah_train_phi = [support]
        return support

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Validate under the batch's acquisition vector and report the certified radius."""
        raw = _as_aux_mapping(batch_data) if batch_data is not None else {}
        phi = acquisition_vector(raw, self._lcah_acquisition_key)
        require_finite_acquisition(phi)
        context = dict(
            kwargs.pop("batch_context", None) or {"use_dc": False, "measured_kspace": None}
        )
        context["acquisition"] = phi
        self._lcah_input_rms = None
        metrics = super().validation_step(
            input_batch, target_batch, batch_data=batch_data, batch_context=context, **kwargs
        )
        if self._lcah_report_radius and isinstance(metrics, dict):
            metrics.update(self._certificate_metrics(phi, float(self._lcah_input_rms)))  # ty: ignore[invalid-argument-type]
        return metrics

    def _validation_forward(
        self,
        input_batch: torch.Tensor,
        batch_context: dict[str, Any],
        **kwargs: Any,
    ) -> torch.Tensor:
        """Forward the pre_model-adapted input under its acquisition vector, as training does."""
        phi = batch_context["acquisition"]
        # The certificate covers the prepared images graded here: keep their largest per-image RMS.
        rms = input_batch.detach().square().sum(dim=1).flatten(1).mean(dim=1).max().sqrt()
        seen = self._lcah_input_rms
        self._lcah_input_rms = rms if seen is None else torch.maximum(seen, rms)
        if phi.ndim > 1 and phi.shape[0] not in (1, input_batch.shape[0]):
            raise ValueError(
                f"validation batch carries {phi.shape[0]} acquisition vector(s) for "
                f"{input_batch.shape[0]} input rows; refusing to broadcast a protocol "
                "onto rows it was not recorded for."
            )
        phi = _batched(phi, input_batch)
        if phi.shape[0] != input_batch.shape[0]:
            phi = phi.expand(input_batch.shape[0], -1)
        return self.env.generator(input_batch, phi)

    def _certificate_metrics(self, phi: torch.Tensor, input_rms: float) -> dict[str, float]:
        """Mean and max certified radius over the batch's protocols, valid for RMS <= ``input_rms``."""
        if not self._lcah_train_phi:
            if not getattr(self, "_lcah_radius_skip_logged", False):
                self._lcah_radius_skip_logged = True
                logger.info(
                    "[LCAH] validation before any training step: no training support, "
                    "certified radius not reported for this pass."
                )
            return {}
        model = self.env.generator
        rows = phi.reshape(-1, phi.shape[-1]) if phi.ndim > 1 else phi.unsqueeze(0)
        support = self._collapse_support()
        # One Lipschitz bound for every row: it takes an SVD and a host read per layer.
        lipschitz = model.acquisition_lipschitz(input_rms)
        radii = torch.stack(
            [extrapolation_radius(lipschitz, row, support) for row in rows.to(support.device)]
        )
        return {
            "val_lcah_certified_radius": float(radii.mean()),
            "val_lcah_certified_radius_max": float(radii.max()),
            "val_lcah_lipschitz_product": lipschitz,
            "val_lcah_certified_input_rms": input_rms,
        }


__all__ = [
    "AcquisitionHypernetworkStrategy",
    "acquisition_vector",
    "require_finite_acquisition",
]
