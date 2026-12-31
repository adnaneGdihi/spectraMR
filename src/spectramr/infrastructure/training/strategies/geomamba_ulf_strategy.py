"""GeoMamba-ULF training strategy for ULF→HF MRI super-resolution.

Orchestrates the full forward path described in the GeoMamba-ULF
plan §3:

.. math::

    \\hat I_{HF}^{(c)} = R\\!\\left(
        \\pi^{-1} \\circ f_\\theta^{(c)} \\circ \\pi
        \\circ \\varphi^{-1}(I_{LF}^{(c)})
    \\right)\\Big|_F

Per-step responsibilities:

1. Pull ``input``, ``target`` and per-volume contrast id from the batch.
2. (Optional) Apply :class:`PhysicalUnwarp` (B0 + grad-NL + Maxwell)
   to the input when field maps are present in the batch metadata.
3. Forward through the generator (whose own forward path handles
   the foreground SFC, contrast-conditioned Mamba and background
   re-embedding via the brain mask).
4. Compute composite loss: foreground-masked L1 (or per-contrast
   uncertainty-weighted L1) + optional cubical PH-W2 + optional
   Beltrami diagnostic.
5. Return the loss dict to the trainer.

Per CLAUDE.md, all services are resolved via
:func:`spectramr.infrastructure.di.resolve_service`, never instantiated
directly. The three composite-loss weights (``l1``, ``cubical_ph_w2``,
``beltrami_diagnostic``) come from the loss-weight table
(:func:`~spectramr.infrastructure.training.strategies.loss_folding.declared_loss_weights`):
the ``losses.image_losses`` entries, or an author-written
``losses.<section>.lambda_<name>``; the table refuses a term declared at two
different values, and an undeclared term is an absent one. Per-paradigm
parameters live in ``config.training.geomamba_ulf``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, ClassVar, cast

import torch

from spectramr.config.schemas.enums import LifecycleStage
from spectramr.core.module_utils import unwrap_model
from spectramr.core.volume_layout import from_depth_second, to_depth_second
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.distributed.owned_modules import OWNED_MODULE
from spectramr.infrastructure.physics.ulf_unwarp import UlfUnwarp
from spectramr.infrastructure.training.step_io import TrainingStepInput
from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
from spectramr.infrastructure.training.strategies.engine import (
    LossTerm,
    Prediction,
    PreparedInputs,
    StepContext,
)
from spectramr.infrastructure.training.strategies.engine.inline_objective import (
    InlineObjectiveMixin,
)
from spectramr.infrastructure.training.strategies.engine.terms import Term
from spectramr.infrastructure.training.strategies.listed_loss_build import build_listed_losses
from spectramr.infrastructure.training.strategies.loss_folding import declared_loss_weights
from spectramr.infrastructure.training.strategies.mixins.metrics_mixin import (
    _require_image_like,
    validation_prepared_input,
)
from spectramr.infrastructure.training.strategies.mixins.validation_context import fold_depth
from spectramr.infrastructure.training.strategies.validation_windowing import validation_forward
from spectramr.models.capabilities import StrategyCapabilities
from spectramr.models.losses.elementary import shared_loss
from spectramr.models.losses.registry import create_loss

logger = logging.getLogger(__name__)


_UNCERTAINTY = "masked_uncertainty_multi_contrast"

#: Topology of a 3-D volume, which its 2-D slices do not have.
_VOLUME_METRICS = frozenset({"cubical_ph_w2_distance"})


class GeoMambaULFStrategy(InlineObjectiveMixin, BaseTrainingStrategy):
    """Training strategy for paired ULF→HF MRI super-resolution.

    See module docstring for the per-step responsibilities. The
    strategy is registered in
    :attr:`spectramr.infrastructure.training.strategy_factory.TrainingStrategyFactory.STRATEGY_CLASS_PATHS`
    under the short name ``"geomamba_ulf"``.
    """

    capabilities = StrategyCapabilities(
        paradigm="geomamba_ulf",
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    inference_family: ClassVar[str | None] = "geomamba_ulf"

    # parallel_compat: The uncertainty weights are an owned module, built in __init__ when
    # enabled and run via call_owned. The SFC linearizer broadcasts rank 0's curve itself.
    parallel_compat = frozenset({"replicated"})

    @classmethod
    def owned_module_declarations(cls, config: Any) -> tuple[tuple[str, str], ...]:
        on = _UNCERTAINTY in declared_loss_weights(config)
        own = (("_uncertainty_loss", OWNED_MODULE),) if on else ()
        return (*super().owned_module_declarations(config), *own)

    #: Loss ownership (cohort review 2026-09-03). The three terms are computed
    #: here, and nothing else declared on ``losses.image_losses`` reaches the
    #: objective: this strategy folds none of the builder's modules. The pair
    #: is the contract the loss-ownership witness reads off a strategy class
    #: (``declared_inline_losses`` / ``declared_folds_image_losses`` in
    #: ``loss_folding``, landing with the mrixfields review); a declared entry
    #: outside ``inline_losses`` is a dropped term, not an objective.
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset(
        {"beltrami_diagnostic", _UNCERTAINTY}
    )
    inline_losses: ClassVar[frozenset[str] | None] = frozenset(
        {"l1", "cubical_ph_w2", "beltrami_diagnostic", _UNCERTAINTY}
    )
    folds_image_losses: ClassVar[bool | None] = False
    inline_warmup_ramps: ClassVar[dict[str, str]] = {
        "cubical_ph_w2": "training.geomamba_ulf.topology.warmup_epochs",
        "beltrami_diagnostic": "training.geomamba_ulf.topology.warmup_epochs",
    }

    def _setup_strategy_specific_components(self) -> None:
        """Read paradigm-specific parameters from `config.training.geomamba_ulf`."""
        super()._setup_strategy_specific_components()

        geo_cfg = getattr(self.config.training, "geomamba_ulf", None)
        # All three weights come from the loss-weight table: the
        # ``losses.image_losses`` entries or an author-written
        # ``losses.<section>.lambda_<name>`` (the table refuses the two at
        # different values). The strategy used to read ``l1`` from
        # ``losses.reconstruction.lambda_l1`` -- a schema default, never
        # author-written on this cohort -- and the two topology terms through
        # its own resolver, so the same YAML weighed differently here than in
        # every other strategy (cohort review 2026-09-03). An absent entry is
        # an absent term (0.0), never a silent default.
        weights = declared_loss_weights(self.config)
        fidelity = _UNCERTAINTY if _UNCERTAINTY in weights else "l1"
        self._lambda_l1 = float(weights.get(fidelity, 0.0))
        if self._lambda_l1 <= 0.0:
            raise ValueError(
                "GeoMambaULFStrategy computes an L1 fidelity term whose weight lives on "
                "losses.image_losses: declare `- {name: l1, weight: <w>}` there (or "
                f"`- {{name: {_UNCERTAINTY}, weight: <w>}}` for the per-contrast uncertainty L1)."
            )

        # P3 warmup: ramp PH and Beltrami weights linearly from 0 to their
        # target value over the first `warmup_epochs` epochs, then hold.
        topo_cfg = getattr(geo_cfg, "topology", None) if geo_cfg is not None else None
        self._topology_warmup_epochs = (
            int(getattr(topo_cfg, "warmup_epochs", 0)) if topo_cfg is not None else 0
        )
        # The declared PH knobs; _get_ph_loss builds the loss from them.
        self._topology_cfg = topo_cfg
        self._topology_provenance: dict[str, Any] = {}
        # Physical unwarp of the input. Built only when the block is declared, so an
        # arm without it trains as before.
        self._ulf_unwarp = self._build_ulf_unwarp(geo_cfg)

        # Lazy-construct the topology losses on first use to defer any
        # gudhi/POT import cost (and to make the strategy importable
        # without the [topology] extra installed).
        self._ph_loss: torch.nn.Module | None = None
        self._beltrami_loss: torch.nn.Module | None = None

        # FiLM contrast vocabulary — defaults to T1/T2/FLAIR via
        # config.training.geomamba_ulf.film.n_contrasts.
        self._film_n_contrasts = geo_cfg.film.n_contrasts if geo_cfg is not None else 3

        # Bridge the metric-SFC SSOT (config.training.geomamba_ulf.metric_sfc)
        # onto the generator. The model is built from config.model by the
        # factory, which never sees the geomamba_ulf training block, so without
        # this the entire MetricSFCConfig (beta / smoothing_sigma / connectivity
        # / cache_dir) was inert and the model's lazy linearizer always used the
        # hard-coded defaults — making abl_no_metric_sfc (beta=0) byte-identical
        # to v0 and the beta-HPO sweep six identical runs. Applied at setup,
        # before any forward, so it lands before the lazy linearizer is built.
        self._apply_metric_sfc_config(geo_cfg)

        # Declaring the masked_uncertainty_multi_contrast entry replaces the
        # foreground-masked L1 above (Kendall & Gal 2018); its weight multiplies it.
        self._uncertainty_enabled = _UNCERTAINTY in declared_loss_weights(self.config)
        self._uncertainty_loss: torch.nn.Module | None = None
        if self._uncertainty_enabled:
            self._uncertainty_loss = self._build_uncertainty_loss()
            self.register_owned_module("_uncertainty_loss", self._uncertainty_loss)
            self._register_uncertainty_group(getattr(self.env, "opt_g", None))

    def _build_uncertainty_loss(self) -> torch.nn.Module:
        return build_listed_losses(
            self.config.losses,
            (_UNCERTAINTY,),
            self.device,
            fixed={_UNCERTAINTY: {"n_contrasts": self._film_n_contrasts}},
        )[_UNCERTAINTY]

    def _register_uncertainty_group(self, opt: Any) -> None:
        """Hand the learnable per-contrast log-sigma to ``opt_g`` at the learning rate ``opt_g`` uses."""
        if opt is None or self._uncertainty_loss is None:
            return
        existing = {p for g in opt.param_groups for p in g["params"]}
        new_params = [p for p in self._uncertainty_loss.parameters() if p not in existing]
        if new_params:
            head = opt.param_groups[0]
            self._uncertainty_group_lr = float(head.get("initial_lr", head["lr"]))
            opt.add_param_group({"params": new_params, "lr": self._uncertainty_group_lr})

    def strategy_state_dict(self) -> dict[str, Any]:
        """The owned state, stamped with the lr its optimizer group was created at."""
        state = super().strategy_state_dict()
        lr = getattr(self, "_uncertainty_group_lr", None)
        if lr is not None:
            state["uncertainty_group_lr"] = lr
        return state

    def load_strategy_state_dict(
        self, state: dict[str, Any] | None, *, load_optimizer: bool = True
    ) -> None:
        """Refuse a checkpoint written before the group lr followed ``opt_g`` (its saved lr is stale)."""
        if (
            state
            and load_optimizer
            and getattr(self, "_uncertainty_group_lr", None) is not None
            and "uncertainty_group_lr" not in state
        ):
            raise RuntimeError(
                "This checkpoint predates the uncertainty-group learning-rate fix: its saved "
                "optimizer group carries the wrong lr, so resuming would train log-sigma at it. "
                "Start a fresh run, or resume with checkpoint.load_optimizer_state: false."
            )
        super().load_strategy_state_dict(state, load_optimizer=load_optimizer)

    @staticmethod
    def _build_ulf_unwarp(geo_cfg: Any) -> UlfUnwarp | None:
        """Build the unwarp from ``training.geomamba_ulf.unwarp`` when it is declared."""
        if geo_cfg is None or "unwarp" not in getattr(geo_cfg, "model_fields_set", ()):
            return None
        return UlfUnwarp(geo_cfg.unwarp)

    def _prepare_input(self, input_batch: torch.Tensor, batch: Any) -> torch.Tensor:
        """The depth-second model input: the loader volume, unwarped when declared.

        The loader delivers ``[B, C, H, W, D]``; the unwarp and ``GeoMambaUNet`` read
        ``[B, C, D, H, W]``. This is the one place that conversion happens. Validation
        calls it too, so training and validation see the same correction.
        """
        volume = to_depth_second(input_batch)
        if self._ulf_unwarp is None:
            return volume
        return self._ulf_unwarp.apply(volume, batch)

    def _run_generator(
        self,
        model: torch.nn.Module,
        input_batch: torch.Tensor,
        batch: Any,
        mask: torch.Tensor | None,
        contrast_id: torch.Tensor | None,
    ) -> torch.Tensor:
        """Run the generator in its depth-second frame and return the raw output.

        Callers convert the output back to the loader layout for the depth-last target.
        The Beltrami term keeps the raw frame, because its displacement components are
        tied to the model's grid.
        """
        model_mask = None if mask is None else to_depth_second(mask)
        return model(
            self._prepare_input(input_batch, batch),
            mask=model_mask,
            contrast_id=contrast_id,
        )

    def _apply_metric_sfc_config(self, geo_cfg: Any) -> None:
        """Push ``config.training.geomamba_ulf.metric_sfc`` onto the generator.

        The generator is built from ``config.model`` by the model factory,
        which never sees the ``geomamba_ulf`` training block. Without this
        bridge the ``MetricSFCConfig`` knobs are inert and the model's lazy
        ``MetricSFCLinearizer`` always uses its hard-coded defaults. We set the
        values on the (unwrapped) model before any forward runs, so they land
        before the linearizer is lazily built on the first step.
        """
        metric_cfg = getattr(geo_cfg, "metric_sfc", None) if geo_cfg is not None else None
        if metric_cfg is None:
            return
        model = getattr(self.env, "generator", None)
        model = unwrap_model(model)
        if model is None or not hasattr(model, "sfc_beta"):
            # The block is default-filled; only an arm that wrote it expects it to act.
            if "metric_sfc" in getattr(geo_cfg, "model_fields_set", ()):
                raise ValueError(
                    "training.geomamba_ulf.metric_sfc is declared, but the generator "
                    f"{type(model).__name__} has no metric space-filling curve "
                    "(no `sfc_beta`), so nothing would apply it (#1752). Remove the "
                    "block or use a model with a metric SFC linearizer."
                )
            return
        model.sfc_beta = float(getattr(metric_cfg, "beta", model.sfc_beta))
        model.sfc_smoothing_sigma = float(
            getattr(metric_cfg, "smoothing_sigma", model.sfc_smoothing_sigma)
        )
        model.sfc_connectivity = int(getattr(metric_cfg, "connectivity", model.sfc_connectivity))
        model.sfc_cache_dir = getattr(metric_cfg, "cache_dir", model.sfc_cache_dir)

    # ------------------------------------------------------------------
    # Loss computation
    # ------------------------------------------------------------------

    def _step_inputs(self, step: TrainingStepInput) -> PreparedInputs:
        model = step.extras.get("model") or getattr(self.env, "generator", None)
        if model is None:
            raise RuntimeError(
                "GeoMambaULFStrategy: no generator available — pass "
                "`model=` kwarg or ensure `env.generator` is set."
            )

        batch = step.extras.get("batch", {}) or {}
        context = {
            "model": model,
            "batch": batch,
            "mask": self._extract_mask(batch, step.input_batch),
            "contrast_id": self._extract_contrast_id(batch, step.input_batch),
            "target": step.target_batch,
        }
        return PreparedInputs(step.input_batch, batch_context=context)

    def _step_prediction(self, prepared: PreparedInputs) -> Prediction:
        context = prepared.batch_context
        raw_prediction = self._run_generator(
            context["model"],
            prepared.model_input,
            context["batch"],
            context["mask"],
            context["contrast_id"],
        )
        # The raw depth-second frame is what the Beltrami term grades.
        return Prediction(from_depth_second(raw_prediction), intermediates=[raw_prediction])

    def _plan_step(self, step: TrainingStepInput) -> tuple[TrainingStepInput, tuple[LossTerm, ...]]:
        """The fidelity term, and the topology terms the arm weighs above 0 at this epoch."""
        if self._uncertainty_loss is not None:
            recon = Term("loss_uncertainty_multi_contrast", self._uncertainty_term, _UNCERTAINTY)
        else:
            recon = Term("loss_l1", self._l1_term, "l1")
        terms = [recon]

        # P3 warmup factor for the topology losses. Linearly ramps both
        # PH and Beltrami weights from 0 -> target over `warmup_epochs`.
        warmup = self._topology_warmup_factor(step.epoch)

        # Optional: cubical PH-W2 loss, skipped when the arm does not declare it or
        # weighs it 0. Lazy-constructed so the strategy loads without [topology].
        effective_ph_w2 = self._optional_live_weight("cubical_ph_w2") * warmup
        if effective_ph_w2 > 0:
            terms.append(Term("loss_cubical_ph_w2", self._ph_term, effective_ph_w2))

        # Optional: Beltrami on the model's displacement field. The head must be on:
        # the old check on a 2-channel intensity output was never reachable.
        lambda_beltrami = self._optional_live_weight("beltrami_diagnostic")
        effective_beltrami = lambda_beltrami * warmup
        if effective_beltrami > 0:
            beltrami = self._beltrami_term(lambda_beltrami)
            terms.append(Term("loss_beltrami_diagnostic", beltrami, effective_beltrami))
        return step, tuple(terms)

    def _uncertainty_term(self, ctx: StepContext) -> torch.Tensor:
        """Per-contrast uncertainty-weighted L1 (P2)."""
        return self.call_owned(
            "_uncertainty_loss",
            ctx.graded.pred,
            ctx.target,
            mask=ctx.prepared.batch_context["mask"],
            contrast_id=ctx.prepared.batch_context["contrast_id"],
        )

    def _l1_term(self, ctx: StepContext) -> torch.Tensor:
        """Foreground-masked L1, plain L1 on a batch with no mask (v0/P0+P1 default)."""
        mask = ctx.prepared.batch_context["mask"]
        if mask is None:
            return shared_loss("l1")(ctx.graded.pred, ctx.target)
        mask_5d = self._broadcast_mask(mask, ctx.graded.pred)
        return shared_loss("masked_l1")(ctx.graded.pred, ctx.target, weights=mask_5d)

    def _ph_term(self, ctx: StepContext) -> torch.Tensor:
        # _get_ph_loss raises if the [topology] extra is missing — no silent
        # skip (the PH term is this arm's headline claim).
        mask = ctx.prepared.batch_context["mask"]
        return self._get_ph_loss()(ctx.graded.pred, ctx.target, mask=mask)

    def _beltrami_term(self, lambda_beltrami: float) -> Callable[[StepContext], torch.Tensor]:
        def of(ctx: StepContext) -> torch.Tensor:
            model = ctx.prepared.batch_context["model"]
            displacement = getattr(unwrap_model(model), "last_displacement", None)
            if displacement is None:
                raise ValueError(
                    f"beltrami_diagnostic is weighted {lambda_beltrami} but the model "
                    "produced no displacement field. Set model.model_kwargs.displacement_head: "
                    "true, or delete the beltrami_diagnostic entry."
                )
            (raw_prediction,) = ctx.prediction.intermediates
            return self._get_beltrami_loss()(raw_prediction, displacement=displacement)

        return of

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Score the volume with its own contrast and brain mask, as training does.

        FiLM and the foreground SFC both read the contrast and the mask, so the
        default validation (which passes neither) scores a different model.
        """
        computer = self.validation_metrics_computer
        if not computer.get_metric_names():
            return {}
        batch = batch_data if batch_data is not None else {}
        input_batch = validation_prepared_input(self, input_batch.to(self.device, non_blocking=True))
        target_batch = target_batch.to(self.device, non_blocking=True)
        mask = self._extract_mask(batch, input_batch)
        contrast_id = self._extract_contrast_id(batch, input_batch)
        if contrast_id is None and self._film_n_contrasts > 1:
            raise ValueError(
                "GeoMambaULF validation needs each volume's contrast_id/contrast_idx: "
                f"film.n_contrasts={self._film_n_contrasts} and the batch carries neither. "
                "Defaulting to contrast 0 would score the wrong FiLM parameters."
            )
        generator = self.env.generator
        generator.eval()
        output = self._windowed_validation_forward(
            generator, input_batch, batch, mask, contrast_id
        )
        metrics = self._score_validation_output(output, target_batch)
        generator.train()
        return metrics

    def _score_validation_output(
        self, output: torch.Tensor, target_batch: torch.Tensor
    ) -> dict[str, float]:
        """Score 2-D slices, as ``ModelValidationMixin`` scores the baselines this arm is compared
        with; a metric in ``_VOLUME_METRICS`` is scored on the volume."""
        _require_image_like(output, target_batch, type(self).__name__)
        computer = self.validation_metrics_computer
        val_config = getattr(self.config, "validation", None)
        names = computer.get_metric_names()
        volume = [n for n in names if n in _VOLUME_METRICS]
        slices, targets = fold_depth(output)[0], fold_depth(target_batch)[0]
        # The preview reuses these: its own forward gets 2-D slices, which this model refuses.
        self._last_visual_pred, self._last_visual_target = slices.detach(), targets.detach()
        views = self._metric_transform_views(slices, targets, val_config)
        metrics = views.compute(computer, only=[n for n in names if n not in volume])
        if volume:
            whole = self._metric_transform_views(output, target_batch, val_config)
            metrics |= whole.compute(computer, only=volume)
        return metrics

    def _windowed_validation_forward(
        self,
        generator: torch.nn.Module,
        input_batch: torch.Tensor,
        batch: Any,
        mask: torch.Tensor | None,
        contrast_id: torch.Tensor | None,
    ) -> torch.Tensor:
        """The generator at the training patch: the scan curve is built for that one grid."""
        channels = input_batch.shape[1]
        stacked = input_batch
        if mask is not None:  # travels as a channel, so each window gets its own part
            mask_channel = mask.expand(input_batch.shape[0], -1, *input_batch.shape[2:])
            stacked = torch.cat([input_batch, mask_channel], dim=1)

        def predict(x: torch.Tensor, contrast_id: torch.Tensor | None = None) -> torch.Tensor:
            window_mask = None if mask is None else x[:, channels:]
            raw = self._run_generator(generator, x[:, :channels], batch, window_mask, contrast_id)
            return from_depth_second(raw)

        return validation_forward(predict, stacked, self.config, {"contrast_id": contrast_id})

    def _topology_warmup_factor(self, epoch: int) -> float:
        """Linear 0 → 1 ramp over the first ``warmup_epochs`` epochs."""
        warmup_epochs = self._topology_warmup_epochs
        if warmup_epochs <= 0:
            return 1.0
        return float(min(max(epoch + 1, 0) / warmup_epochs, 1.0))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_ph_loss(self) -> torch.nn.Module:
        if self._ph_loss is not None:
            return self._ph_loss
        try:
            from spectramr.config.schemas.training.geomamba_ulf import TopologyConfig
            from spectramr.models.losses.cubical_ph_w2_loss import (
                CubicalPHWassersteinLoss,
            )

            topo = self._topology_cfg if self._topology_cfg is not None else TopologyConfig()
            self._ph_loss = cast(
                CubicalPHWassersteinLoss,
                create_loss(
                    "cubical_ph_w2",
                    homology_dims=tuple(topo.ph_dimensions),
                    wasserstein_p=topo.wasserstein_p,
                    stratify_subvolumes=topo.stratify_subvolumes,
                ),
            )
            # Declared and applied side by side, so a reader can see a dropped knob.
            self._topology_provenance = {
                "cubical_ph_w2": {
                    "declared": {
                        "ph_dimensions": list(topo.ph_dimensions),
                        "wasserstein_p": topo.wasserstein_p,
                        "stratify_subvolumes": topo.stratify_subvolumes,
                    },
                    "applied": {
                        "homology_dims": list(self._ph_loss.homology_dims),
                        "wasserstein_p": self._ph_loss.wasserstein_p,
                        "stratify_subvolumes": self._ph_loss.stratify_subvolumes,
                    },
                }
            }
            return self._ph_loss
        except ImportError as exc:
            # Fail loud, do NOT warn-and-skip. This method is reached only when
            # cubical_ph_w2 weight > 0, i.e. the arm's headline claim IS the
            # persistent-homology term. Silently returning None degraded the arm
            # to plain L1 while it smoke-PASSed — pitfall #16 (inert facade) +
            # #10 (silent degrade) at the strategy layer, after the loss class
            # itself correctly raises (#9). Install with:
            #     pip install -e ".[topology]"   (or: make install-topology)
            raise RuntimeError(
                "GeoMambaULFStrategy: cubical_ph_w2 weight is non-zero but the "
                "[topology] extra (gudhi/POT) is not installed. Install it with "
                '`pip install -e ".[topology]"` or `make install-topology`, or '
                "set the cubical_ph_w2 weight to 0 to disable the PH term."
            ) from exc

    def _snapshot_context(self) -> dict[str, Any]:
        """Stamp the resolved PH knobs (pitfall 15) into the snapshot manifest."""
        extra = super()._snapshot_context()
        extra.update(self._topology_provenance)
        if self._ulf_unwarp is not None:
            extra["unwarp"] = self._ulf_unwarp.provenance()
        return extra

    def _get_beltrami_loss(self) -> torch.nn.Module | None:
        if self._beltrami_loss is not None:
            return self._beltrami_loss
        self._beltrami_loss = build_listed_losses(
            self.config.losses, ("beltrami_diagnostic",), self.device
        )["beltrami_diagnostic"]
        return self._beltrami_loss

    @staticmethod
    def _extract_mask(batch: dict[str, Any], input_batch: torch.Tensor) -> torch.Tensor | None:
        for key in ("foreground_mask", "mask", "brain_mask"):
            mask = read_batch_field(batch, key)
            if mask is None:
                continue
            if hasattr(mask, "data"):  # TorchIO Image-like
                mask = mask.data
            if isinstance(mask, torch.Tensor):
                return mask.to(device=input_batch.device, dtype=input_batch.dtype)
        return None

    @staticmethod
    def _extract_contrast_id(
        batch: dict[str, Any], input_batch: torch.Tensor
    ) -> torch.Tensor | None:
        # Datasets disagree on the key: m4raw / slice_dataset and the default
        # collation emit ``contrast_idx``; mrixfields emits ``contrast_id``.
        # Read BOTH so FiLM contrast-conditioning actually fires — reading only
        # ``contrast_id`` silently dropped the ``contrast_idx`` key the loaders
        # do emit, collapsing the model to the same (gamma, beta) for every
        # contrast. (nifti_paired emits neither yet — backlog item.)
        cid = read_batch_field(batch, "contrast_id", "contrast_idx")
        if cid is None:
            return None
        if isinstance(cid, torch.Tensor):
            return cid.to(device=input_batch.device, dtype=torch.long)
        return torch.tensor(cid, device=input_batch.device, dtype=torch.long)

    @staticmethod
    def _broadcast_mask(mask: torch.Tensor, prediction: torch.Tensor) -> torch.Tensor:
        if mask.shape == prediction.shape:
            return mask
        # Common cases: (B, 1, D, H, W) → broadcast to channels;
        # (B, D, H, W) → unsqueeze(1) and broadcast;
        # (D, H, W) → expand to (B, 1, D, H, W).
        if mask.ndim == 5:
            return mask.expand_as(prediction)
        if mask.ndim == 4:  # (B, D, H, W)
            return mask.unsqueeze(1).expand_as(prediction)
        if mask.ndim == 3:  # (D, H, W)
            return mask.unsqueeze(0).unsqueeze(0).expand_as(prediction)
        raise ValueError(
            f"Cannot broadcast mask of shape {tuple(mask.shape)} to "
            f"prediction shape {tuple(prediction.shape)}"
        )


__all__ = ["GeoMambaULFStrategy"]
