"""One-Shot Multi-Parameter Mapping Strategy (idea 10).

Plan: TODO/integration_plan_ulf_cheap_fast_mri.md §10.

Joint estimation of (T1, T2, PD, segmentation) from a single
multi-contrast acquisition. Uses Kendall-style learnable uncertainty
weighting + Bloch-self-consistency regulariser.
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Any, ClassVar, cast

import torch

from spectramr.config.schemas.data.scanner_twin_policy_limits import refuse_for_scan_agent
from spectramr.config.schemas.enums import LifecycleStage, Regime, Task
from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.distributed.owned_modules import (
    OWNED_MODULE,
    OWNED_OPTIMIZED_MODULE,
    OwnedParameter,
)
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss
from spectramr.models.losses.registry import create_loss

from .course_objective import CourseObjective
from .engine import LossTerm
from .multi_param_acquisition import (
    check_network,
    draw_present,
    likelihood_error,
    log_var_of,
)
from .multi_param_contrast_sets import check_contrast_sets
from .multi_param_inputs import strategy_inputs
from .multi_param_step import MapLosses, MapOrImageStep
from .multi_param_terms import (
    item_weights,
    lesion_weights,
    log_error,
    lookup,
    map_mask,
    require,
    segmentation_loss,
)
from .multi_param_universal import (
    check_universal,
    contrast_loss,
    term_keys,
    universal_losses,
)
from .multi_param_validation import MultiParameterValidationMixin
from .reconstruction import ReconstructionTrainingStrategy
from .scan_agent_episodes import infer_blocker
from .scan_agent_objective import ScanAgentObjective

logger = logging.getLogger(__name__)


class OneShotMultiParameterStrategy(MultiParameterValidationMixin, ReconstructionTrainingStrategy):
    """Reconstruction-derived strategy that emits multi-parameter heads."""

    # parallel_compat: the generator is only called through its forward, the same number of times on
    # every rank where that forward is collective. The log-sigma parameter joins the generator's
    # optimizer after the wrap, so owned_module_declarations refuses it under fsdp and deepspeed.
    parallel_compat = frozenset({"replicated", "sharded"})

    #: Joint (T1, T2, PD) estimation anchored by a Bloch signal-synthesis consistency
    #: loss that RAISES rather than degrade when the physics anchor cannot be fed.
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="multi_param_mapping",
        workflows=frozenset({Regime.QUANTITATIVE}),
        tasks=frozenset({Task.PARAMETER_MAPPING}),
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    #: The objective is ``training.multi_parameter``; no ``losses`` entry is read.
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = False
    folded_loss_lists: ClassVar[frozenset[str] | None] = frozenset()

    @classmethod
    def owned_module_declarations(cls, config: Any) -> tuple[tuple[str, str], ...]:
        cfg = getattr(config.training, "multi_parameter", None)
        weighted = getattr(cfg, "uncertainty_weighting", False)
        own = (("_log_sigmas", OWNED_MODULE),) if weighted else ()
        agent = getattr(cfg, "scan_agent", None) is not None
        own = (*own, ("_agent_nets", OWNED_OPTIMIZED_MODULE)) if agent else own
        return (*super().owned_module_declarations(config), *own)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        cfg = getattr(self.config.training, "multi_parameter", None)
        if cfg is None:
            raise ValueError(
                "OneShotMultiParameterStrategy requires training.multi_parameter "
                "to be set in the YAML."
            )
        self._mp_cfg = cfg
        if getattr(unwrap_model(self.env.generator), "reads_course", False):
            if getattr(cfg, "scan_agent", None) is not None:
                raise ValueError("scan_agent scans one time point: a course network is not offered")
            self._course, self._log_sigmas = CourseObjective(self, cfg), None
            return
        check_network(unwrap_model(self.env.generator), cfg)
        if getattr(cfg, "scan_agent", None) is not None:
            refuse_for_scan_agent(getattr(self.config.data, "scanner_twin", None))
            self._agent = ScanAgentObjective(self, cfg)
        data = getattr(self.config, "data", None)
        check_contrast_sets(unwrap_model(self.env.generator), cfg, data)
        check_universal(unwrap_model(self.env.generator), cfg, data)

        # Optional: learnable log-sigma per task for Kendall weighting.
        if cfg.uncertainty_weighting:
            n_tasks = len(cfg.parameters)
            self._log_sigmas = torch.nn.Parameter(torch.zeros(n_tasks, device=self.device))
            self.register_owned_module("_log_sigmas", OwnedParameter(self._log_sigmas))
            opt = getattr(self.env, "opt_g", None)
            if opt is not None:
                opt.add_param_group({"params": [self._log_sigmas], "lr": 1e-3})
        else:
            self._log_sigmas = None

    def declared_metric_keys(self) -> frozenset[str]:
        keys = super().declared_metric_keys()
        return keys if self._course is not None else keys | term_keys(self._mp_cfg)

    @classmethod
    def standalone_infer_blocker(cls, config: Any) -> str | None:
        return infer_blocker(config)

    def _supervised(self, pred: dict[str, torch.Tensor], batch: Any) -> list[tuple[int, str]]:
        """The declared parameters with a target. One the network does not estimate raises, and so
        does one without a target when no Bloch term would train it."""
        names = list(enumerate(self._mp_cfg.parameters))
        if absent := [n for _, n in names if lookup(pred, n) is None]:
            raise ValueError(
                f"training.multi_parameter.parameters names {absent}, which the network does not "
                f"return: {sorted(pred)}"
            )
        found = [(i, n) for i, n in names if lookup(batch, n) is not None]
        other = getattr(self._mp_cfg, "partial_truth", False) or getattr(
            getattr(self._mp_cfg, "universal", None), "replay", None
        )
        if len(found) < len(names) and self._mp_cfg.bloch_consistency_lambda == 0.0 and not other:
            missing = sorted({n for _, n in names} - {n for _, n in found})
            raise ValueError(
                f"the batch has no target for {missing} and bloch_consistency_lambda is 0, so "
                "nothing would train them"
            )
        return found

    def _contrast_inputs(self, batch: Any) -> dict[str, Any]:
        return strategy_inputs(self, batch)

    def _step_engine(self, terms: tuple[LossTerm, ...] = ()) -> Any:
        image_engine = partial(super()._step_engine, terms)
        return MapOrImageStep(self._map_losses, image_engine, self._weight_table, terms)

    def _map_losses(self, step: TrainingStepInput) -> MapLosses | None:
        """A map and the weighted losses, or None when the backbone returns a single tensor."""
        if self._course is not None:
            return self._course.step(step.extras.get("batch"))
        gen = self.env.generator
        if gen is None:
            raise RuntimeError(
                "multi_param_mapping strategy: env.generator is None — "
                "the DI container did not produce a generator. Check the "
                "ModelBuilder wiring."
            )

        # Not ``x or {}``: a tensor batch has no single truth value and would raise here.
        batch = step.extras.get("batch")
        if batch is None:
            batch = {}

        # Before the forward: a missing key would reach the network as None.
        observed = read_batch_field(batch, "observed_contrasts")
        if observed is None:
            raise ValueError(
                "multi_param_mapping requires batch['observed_contrasts'] of "
                "shape [B, N_c, H, W] (the multi-contrast observations the "
                "parameter maps are fitted from), but the batch supplies "
                f"{sorted(k for k in batch) if isinstance(batch, dict) else type(batch).__name__!r}. "
                "Supply a qMRI multi-contrast dataset that emits the key; "
                "substituting the input tensor would fit T1/T2/PD against the "
                "wrong observations."
            )
        inputs = self._contrast_inputs(batch)
        if p := getattr(self._mp_cfg, "contrast_dropout", 0.0):
            held = inputs.get("present")
            inputs["present"] = draw_present(*observed.shape[:2], p, observed.device, held)
        pred = gen(observed, **inputs)
        if not isinstance(pred, dict):
            return None
        output = next(v for v in pred.values() if isinstance(v, torch.Tensor))
        return output, self._losses_of(pred, observed, batch, inputs.get("present"))

    def _losses_of(
        self,
        pred: dict[str, torch.Tensor],
        observed: torch.Tensor,
        batch: Any,
        present: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """The per-task terms, the optional contrast and Bloch terms, and their total."""
        outputs: dict[str, torch.Tensor] = {}
        device = self.device
        # Per-task losses + Kendall weighting.
        task_losses: dict[str, torch.Tensor] = {}
        supervised = self._supervised(pred, batch)
        # One DDP forward per step, and only when its output reaches the loss.
        log_sigmas = (
            self.call_owned("_log_sigmas") if self._log_sigmas is not None and supervised else None
        )
        boost = getattr(self._mp_cfg, "lesion_boost", 0.0)
        if getattr(self._mp_cfg, "partial_truth", False) and lookup(batch, "lesion_mask") is None:
            boost = 0.0
        likelihood = getattr(self._mp_cfg, "likelihood", "none")
        for i, name in supervised:
            value, target = require(pred, name), require(batch, name)
            if name == "segmentation":
                keep = item_weights(batch, torch.ones_like(target), name, "lesion_mask")
                cnr = read_batch_field(batch, "lesion_cnr")
                task_loss = segmentation_loss(value, target, cnr, keep)
            else:
                weights = lesion_weights(batch, map_mask(batch, target), boost)
                weights = item_weights(batch, weights, name, f"{name}_ms")
                if likelihood == "none":
                    task_loss = log_error(value, target, name, weights)
                else:
                    task_loss = likelihood_error(
                        likelihood,
                        value,
                        cast(torch.Tensor, log_var_of(pred, name)),
                        target,
                        name,
                        weights,
                    )
            if log_sigmas is not None:
                ls = log_sigmas[i]
                # A batch without one item's truth says nothing about the task's noise either.
                held = item_weights(batch, torch.ones_like(target), name).amax()
                task_loss = shared_loss("task_uncertainty_weighting")(task_loss, ls, held)
            task_losses[f"loss_{name}"] = task_loss
        if weight := getattr(self._mp_cfg, "contrast_weight", 0.0):
            task_losses["loss_contrasts"] = weight * contrast_loss(
                self._mp_cfg, pred, batch, present
            )
        task_losses.update(universal_losses(self._mp_cfg, pred, batch))

        outputs.update(task_losses)
        outputs["loss_total"] = (
            sum(task_losses.values()) if task_losses else torch.tensor(0.0, device=device)
        )

        # Optional: Bloch self-consistency. The forward-synthesis loss consumes
        # the predicted (T1, T2, PD) maps, the multi-contrast observations, and
        # per-contrast acquisition params. If the user asked for it
        # (lambda > 0) but the data cannot supply those tensors, fail loud
        # rather than swallow the error to a warning (NN#3 / pitfall #10) — a
        # silently-dropped "physics anchor" is a facade (pitfall #16).
        if self._mp_cfg.bloch_consistency_lambda > 0.0:
            from spectramr.models.losses.bloch_signal_synthesis_consistency_loss import (
                split_t1_t2_pd,
            )

            acq = read_batch_field(batch, "acquisition_params")
            if acq is None or not (isinstance(observed, torch.Tensor) and observed.dim() == 4):
                raise ValueError(
                    "multi_param_mapping: bloch_consistency_lambda>0 requires "
                    "batch['acquisition_params'] (a list of per-contrast "
                    "{TR_ms, TE_ms, FA_deg}) and batch['observed_contrasts'] of "
                    "shape [B, N_c, H, W]. Supply a qMRI multi-contrast dataset, "
                    "or set training.multi_parameter.bloch_consistency_lambda: 0.0."
                )
            if not hasattr(self, "_bloch_loss"):
                self._bloch_loss = create_loss("bloch_signal_synthesis_consistency").to(device)
            t1, t2, pd = split_t1_t2_pd(pred)
            bloch_l = self._bloch_loss(
                t1, t2, pd, observed_contrasts=observed, acquisition_params=acq, adc=pred.get("adc")
            )
            outputs["loss_bloch"] = self._mp_cfg.bloch_consistency_lambda * bloch_l
            outputs["loss_total"] = outputs["loss_total"] + outputs["loss_bloch"]

        return outputs
