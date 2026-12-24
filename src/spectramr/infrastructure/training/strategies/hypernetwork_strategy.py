r"""LCAH -- acquisition-hypernetwork training with a Lipschitz certificate (M3).

Trains :class:`~spectramr.models.encoders.lcah_encoder.LCAHEncoder`, whose
hypernetwork :math:`h_\psi` maps the continuous acquisition vector
:math:`\boldsymbol\varphi=(\mathrm{TE},\mathrm{TR},\mathrm{TI},\alpha,B_0)` to FiLM
modulation for a spectral-normalised target :math:`f_\theta`.

The scientific content is the *certificate*, so it is computed in the module-level
:func:`compute_lcah_loss` (unit-testable without a trainer) rather than buried in
the strategy: with both networks spectral-normalised the prediction drift obeys
:math:`\|\Delta f\| \le L_w L_h\|\Delta\varphi\|`, and the certified radius at an
unseen :math:`\varphi` is reported at validation for free.

``lipschitz_weight > 0`` adds a hinge penalty on the empirical product
:math:`L_wL_h` above ``lipschitz_target``, which tightens the certificate at a
small fidelity cost. It is off by default: the certificate is *valid* either way,
only looser.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any, ClassVar

import torch

from spectramr.infrastructure.training.strategies.hypernetwork_loss import (
    _batched,
    acquisition_vector,
    compute_lcah_loss,
    require_block_matches_model,
    require_finite_acquisition,
)
from spectramr.models.blocks.spectral_lipschitz import extrapolation_radius

from .mixins.reconstruction import _as_aux_mapping
from .reconstruction import ReconstructionTrainingStrategy

logger = logging.getLogger(__name__)


class AcquisitionHypernetworkStrategy(ReconstructionTrainingStrategy):
    """Train a Lipschitz-certified acquisition hypernetwork (LCAH, M3)."""

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities, paradigm="acq_hypernetwork", workflows=None
    )
    #: ``compute_lcah_loss`` computes the L1; the fold folds every other entry.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    #: The certified radius is measured against the training support only.
    validation_restored_state: ClassVar[tuple[str, ...]] = ("_lcah_train_phi",)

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

    def _compute_losses_impl(
        self,
        input_batch: Any = None,
        target_batch: Any = None,
        epoch: int = 0,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Run the FiLM-conditioned forward and fold the declarative image losses."""
        batch = self._resolve_legacy_batch(input_batch, kwargs)
        if batch is None or not hasattr(batch, "get"):
            raise ValueError(
                "AcquisitionHypernetworkStrategy requires a mapping batch "
                f"(dict/TrainingBatch) carrying the acquisition vector; got {type(batch)!r}."
            )
        phi = acquisition_vector(batch, self._lcah_acquisition_key)
        if not getattr(self, "_lcah_phi_checked", False):
            # Once, not per step: the check is a host sync (perf rule 9).
            require_finite_acquisition(phi)
            self._lcah_phi_checked = True
        # The base step hands the pre_model-adapted tensors as input/target_batch;
        # the raw batch carries only the acquisition vector, so the model trains on
        # the same input validation grades.
        if isinstance(input_batch, torch.Tensor) and isinstance(target_batch, torch.Tensor):
            batch = {"input": input_batch, "target": target_batch, self._lcah_acquisition_key: phi}
        out = compute_lcah_loss(
            self.env.generator,
            batch,
            acquisition_key=self._lcah_acquisition_key,
            lambda_l1=self._live_or_static_weight("l1", self._lcah_block_lambda_l1),
            lipschitz_weight=self._lcah_lipschitz_weight,
            lipschitz_target=self._lcah_lipschitz_target,
        )
        # Remember the training acquisition vectors so validation can report the
        # certified radius against the actual training support. Detached and kept
        # on-device: no `.cpu()`/`.item()` in the training loop (perf rule 9).
        if self._lcah_report_radius:
            self._lcah_train_phi.append(phi.detach().reshape(-1, phi.shape[-1]))

        pred = out.pop("prediction", None)
        target_image = out.pop("target_image", None)
        if pred is not None and target_image is not None:
            aux = self._apply_builder_image_losses(pred, target_image, out)
            if aux is not None:
                out["loss_total"] = out["loss_total"] + aux
            self._last_prediction = pred
            self._last_target = target_image
        return out

    def certified_radius_for(self, phi: torch.Tensor) -> torch.Tensor:
        r"""Certified drift radius :math:`L_wL_h\min_i\|\varphi-\varphi_i\|` at ``phi``.

        Args:
            phi: Query acquisition vector ``[acq_dim]``.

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
        return model.certified_radius(phi.to(support.device), support)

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
        metrics = super().validation_step(
            input_batch, target_batch, batch_data=batch_data, batch_context=context, **kwargs
        )
        if self._lcah_report_radius and isinstance(metrics, dict):
            metrics.update(self._certificate_metrics(phi))
        return metrics

    def _validation_forward(
        self,
        input_batch: torch.Tensor,
        batch_context: dict[str, Any],
        **kwargs: Any,
    ) -> torch.Tensor:
        """Forward the pre_model-adapted input under its acquisition vector, as training does."""
        phi = batch_context["acquisition"]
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

    def _certificate_metrics(self, phi: torch.Tensor) -> dict[str, float]:
        """Mean and max certified radius over the batch's protocols, plus ``L_w L_h``."""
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
        lipschitz = float(model.lipschitz_hyper() * model.lipschitz_target())
        radii = torch.stack(
            [extrapolation_radius(lipschitz, row, support) for row in rows.to(support.device)]
        )
        return {
            "val_lcah_certified_radius": float(radii.mean()),
            "val_lcah_certified_radius_max": float(radii.max()),
            "val_lcah_lipschitz_product": lipschitz,
        }


__all__ = [
    "AcquisitionHypernetworkStrategy",
    "acquisition_vector",
    "compute_lcah_loss",
    "require_finite_acquisition",
]
