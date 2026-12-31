"""Grade a solver, or train a network with solvers around it, on items that state their own arrays, axes and references.

``data.dataset_type: solver_items`` serves one item per batch. Every reference named in
``data.solver_items.score`` is scored on its own, in its own unit: ``val_<name>_<metric>``. The first is
the primary one and also reports ``val_<metric>``. ``classical_recon`` runs under ``--validate-only``;
a network under ``physics.solvers`` trains on the primary reference.
"""

from __future__ import annotations

import logging
from contextlib import nullcontext
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage, Regime
from spectramr.core.metrics.registry import shared_metric
from spectramr.core.module_utils import unwrap_model
from spectramr.data.index.solver_items_record import (
    ARRAY_KEY,
    ITEM_KEY,
    REFERENCE_KEY,
    VALID_KEY,
    SolverItem,
)
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.utils.seated_pair import item_loss_pair, known_pair
from spectramr.infrastructure.training.utils.solver_item_scores import output_scores, scored_pair
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.generators.classical_recon_item_checks import check_manifest
from spectramr.models.generators.classical_recon_items import refuse_lattice
from spectramr.models.generators.classical_recon_volumes import mask_bounds_score
from spectramr.models.generators.solver_seats import SeatedGenerator
from spectramr.models.interfaces.bottleneck import scored_reconstruction

from .base import BaseTrainingStrategy
from .engine import LossInputs, LossTerm, Prediction, PreparedInputs
from .engine.inline_objective import InlineObjectiveMixin
from .generator_artifact_hooks import collect_auxiliary_losses
from .loss_folding import fold_skip_set, fold_weights, scheduled_overrides
from .mixins.solve_report import SolveReportMixin
from .rng_streams import validation_seed

__all__ = ["SolverItemsStrategy"]

logger = logging.getLogger(__name__)


class SolverItemsStrategy(InlineObjectiveMixin, SolveReportMixin, BaseTrainingStrategy):
    """``classical_recon``, or a network in its seats, on ``solver_items``."""

    inference_requires: ClassVar[str | None] = (
        "Its generator requires the arrays each item's record names, which infer does not pass."
    )
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="solver_items",
        workflows=frozenset(
            {
                Regime.STRUCTURAL,
                Regime.QUANTITATIVE,
                Regime.FINGERPRINTING,
                Regime.FUNCTIONAL,
                Regime.DIFFUSION_WEIGHTED,
                Regime.PERFUSION,
                Regime.SPECTROSCOPIC,
                Regime.FLOW,
                Regime.DYNAMIC,
            }
        ),
        # No ``tasks``: the solver's row states its task, and not every regime above supports both.
        emitted_metrics=frozenset({"val_loss"}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )
    #: Both steps feed the item as loaded.
    prepares_model_input: ClassVar[bool] = False
    #: The objective is ``losses.image_losses`` alone; ``val_loss`` is the NMSE of the primary
    #: reference for a solver and a network alike.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = True
    #: ``classical_recon`` here needs no loss; a network does (``LossBuilder.validate``).
    trains_nothing_for_a_solver: ClassVar[bool] = True
    parallel_compat = frozenset()

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        self._sampling_checked: set[str] = set()
        generator: Any = unwrap_model(self.env.generator)
        if isinstance(generator, SeatedGenerator):
            # The builder judged every record already (solver_seats.facts).
            for seat in generator.seats.values():
                self._seed(seat)
            return
        if getattr(generator, "items", None) is None:
            raise ConfigurationError(
                "SolverItemsStrategy hands its model the arrays of a solver_items item, and "
                f"{type(generator).__name__} does not read them here. Use model_type: "
                "classical_recon, or name solvers around the network under physics.solvers."
            )
        # Every record, before the first solve: a refused item would only be a failed batch.
        data = self.config.data
        check = check_manifest(
            generator.meta, generator.resolved, generator.params, data, generator.drift_order
        )
        if check.defects:
            raise ConfigurationError("solver_items: " + " | ".join(check.defects))
        self._seed(generator)
        generator.items |= {
            "items": check.items,
            "simulated_items": check.simulated,
            "arrays_read": check.read,
            "arrays_not_read": check.unread,
        }
        logger.info(
            "[solver_items] %s on %d item(s), %d of them SIMULATED; reads %s, leaves %s",
            generator.method,
            check.items,
            check.simulated,
            check.read,
            check.unread,
        )

    @staticmethod
    def _seed(solver: Any) -> None:
        """A method that draws takes the run's seed."""
        if solver.meta["draws"]:
            seed = {"seed": validation_seed("solver_items")}
            solver.params |= seed
            solver.resolved |= seed

    def _own_terms(self) -> tuple[LossTerm, ...]:
        return ()

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        """The network's output against the primary reference is what the image losses grade."""
        generator = getattr(getattr(self, "env", None), "generator", None)
        if not isinstance(unwrap_model(generator), SeatedGenerator):
            raise ConfigurationError(
                "SolverItemsStrategy grades a parameter-free method; run it with --validate-only."
            )
        batch = step.batch
        return PreparedInputs(batch["input"], batch_context={"batch": batch})

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        batch = prepared.batch_context["batch"]
        item, outputs, region = self._solve(batch, prepared.model_input, "data.loader")
        name = self.config.data.solver_items.score[0]
        pred, target = item_loss_pair(
            outputs,
            batch[REFERENCE_KEY + name][0].to(self.device),
            item.references[name],
            region,
            self.config.data.solver_items.up_to.get(name),
            item.holds == "signed",
        )
        return Prediction(
            pred,
            intermediates=[target],
            auxiliary=collect_auxiliary_losses(self.env.generator),
        )

    def _step_pair(
        self, step: TrainingStepInput, prepared: PreparedInputs, prediction: Prediction
    ) -> LossInputs:
        if not fold_weights(
            self.env.losses or {},
            fold_skip_set(type(self)),
            self._weight_table,
            scheduled_overrides(self),
            step.iteration,
        ):
            raise ConfigurationError(
                "a network on solver_items trains on losses.image_losses: none is set."
            )
        return LossInputs(pred=prediction.output, target=prediction.intermediates[0])

    def _check_sampling(self, item: str, metas: list[Any], arrays: dict[str, Any]) -> None:
        """Refuse a regular lattice, once per item: the check reads the mask on the host."""
        if item not in self._sampling_checked and "mask" in arrays:
            refuse_lattice(metas, arrays["mask"])
            self._sampling_checked.add(item)

    def _solve(
        self, batch: Any, input_batch: torch.Tensor, loader: str
    ) -> tuple[SolverItem, dict[str, torch.Tensor], torch.Tensor | None]:
        """The batch's one item, every output for it, and the region its scores cover."""
        if len(input_batch) != 1:
            raise ValueError(
                f"solver_items: items are solved one by one; set {loader}.batch_size: 1, "
                f"not {len(input_batch)}."
            )
        generator, block = self.env.generator, self.config.data.solver_items
        model: Any = unwrap_model(generator)
        item = SolverItem.loads(batch.get(ITEM_KEY)[0])
        data = input_batch[0].to(self.device, non_blocking=True)
        arrays = {name: batch[ARRAY_KEY + name][0].to(data.device) for name in item.arrays}
        seated = isinstance(model, SeatedGenerator)
        metas = [s.meta for s in model.seats.values()] if seated else [model.meta]
        self._check_sampling(batch["file_id"][0], metas, arrays)
        refines = {"refines": item.references[block.score[0]]} if seated else {}
        with nullcontext() if model.training else scored_reconstruction():
            outputs = generator(data, solver_arrays=arrays, image_shape=item.image_shape, **refines)
        region = batch.get(VALID_KEY)
        region = None if region is None else region[0].to(data.device, non_blocking=True)
        if any(map(mask_bounds_score, metas)) and "mask" in arrays:
            mask = arrays["mask"]
            region = mask if region is None else region * mask
        return item, outputs, region

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """The configured metrics of every scored reference of the batch's one item."""
        block = self.config.data.solver_items
        self.env.generator.eval()
        model: Any = unwrap_model(self.env.generator)
        seated = isinstance(model, SeatedGenerator)
        with torch.no_grad():
            item, outputs, region = self._solve(batch_data, input_batch, "validation.loader")
            out: dict[str, Any] = {}
            signed = item.holds == "signed"
            for name in block.score:
                reference = batch_data.get(REFERENCE_KEY + name)[0]
                stated, up_to = item.references[name], block.up_to.get(name)
                own = model.speaking_for(outputs, stated.output) if seated else outputs
                pair = scored_pair(own, reference, stated, region, up_to, signed)
                scores = output_scores(self.validation_metrics_computer, *pair[:2])
                out |= {f"val_{name}_{metric}": value for metric, value in scores.items()}
                if pair[2] is not None:
                    out[f"val_{name}_scale"] = pair[2]
                if name == block.score[0]:
                    out |= {f"val_{metric}": value for metric, value in scores.items()}
                    out["val_loss"] = _nmse(*pair[:2])
                    self._last_visual_pred, self._last_visual_target = map(_plane, pair[:2])
        return out


def _nmse(value: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    value, reference = known_pair(value, reference)
    # The item is one sample.
    nmse = shared_metric("nmse", value.device)
    return nmse(value.reshape(1, -1), reference.reshape(1, -1))


def _plane(x: torch.Tensor) -> torch.Tensor:
    """The first plane of ``x`` as ``[1, 1, H, W]``, zero where it holds no value."""
    x = x.nan_to_num(0.0)
    x = x if x.ndim > 1 else x[None]
    return x.reshape(-1, 1, *x.shape[-2:])[:1]
