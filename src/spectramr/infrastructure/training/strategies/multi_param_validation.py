"""Validation of a mapping network against the classical voxelwise fit of the same images."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from spectramr.core.metrics.outcome import NotApplicableReason, NotApplicableSample
from spectramr.core.metrics.registry import shared_metric
from spectramr.data.batch_types import read_batch_field
from spectramr.infrastructure.distributed.pass_gather import sum_over_data_ranks
from spectramr.infrastructure.physics.coil_sensitivity import coil_support
from spectramr.models.losses.elementary import shared_loss

from .multi_param_acquisition import log_var_of, map_std
from .multi_param_baseline import fit_batch
from .multi_param_contrast_sets import contrast_present
from .multi_param_export import export_outputs
from .multi_param_policy import score_policies
from .multi_param_replay import fitted_gain
from .multi_param_terms import (
    MAP_UNITS,
    item_weights,
    log_error,
    log_maps,
    log_of,
    lookup,
    map_mask,
    protocols_of,
    require,
)
from .multi_param_universal import verification
from .scan_agent_scoring import score_batch

__all__ = ["MultiParameterValidationMixin", "contrast_nmse"]

if TYPE_CHECKING:
    from .reconstruction import ReconstructionTrainingStrategy as _Host
else:
    _Host = object


def contrast_nmse(
    term: Any, pred: dict, batch: Any, mask: torch.Tensor
) -> torch.Tensor | NotApplicableSample:
    """NMSE inside the object of the requested contrasts against their truth, over the items that
    hold it; the object is ``mask``, else where a coil map is nonzero."""
    absent = NotApplicableSample(NotApplicableReason.NO_GROUND_TRUTH_IN_BATCH)
    reference = read_batch_field(batch, "reference_contrasts")
    if reference is None:
        return absent
    value = pred["synthesis"]
    reference = reference.to(value.device, value.dtype)
    if term.contrasts is not None:
        reference = reference[:, term.contrasts]
    maps = read_batch_field(batch, "sensitivity_complex")
    if read_batch_field(batch, "map_mask") is None and maps is not None:
        mask = coil_support(maps.to(value.device))
    mask = mask.to(value.device, value.dtype)
    value = fitted_gain(value, reference, batch, (-2, -1))
    power = (reference.square() * mask).sum((-2, -1))
    error = ((value - reference).square() * mask).sum((-2, -1)) / power.clamp_min(1e-18)
    held = item_weights(batch, (power > 0).to(value.dtype), "reference_contrasts")
    # A host read in validation, as for the maps a batch may lack.
    if not held.any():
        return absent
    return (error * held).sum() / held.sum()


class MultiParameterValidationMixin(_Host):
    """Scores maps where the batch has target maps; other batches keep the base step.

    ``val_<map>_error`` is the mean absolute log ratio of the network and ``val_fit_<map>_error`` that
    of the fit. The condition score compares the squared log error of the two, summed over the maps.
    """

    #: Set when the network forecasts a disease course; it then owns losses and scores.
    _course: Any = None
    #: Attached by the held-out test pass: every output of each item is written through it.
    _test_session_writer: Any = None
    #: Set by ``scan_agent``; it then owns the training step and the scores.
    _agent: Any = None
    #: Without ``scan_agent`` the step below is ``base.train_step``; with it, chains are refused.
    applies_pre_loss_target = True
    delegates_to_base_train_step = True
    _agent_optimizer: Any

    if TYPE_CHECKING:
        _condition_probe: Any
        _mp_cfg: Any
        _session_protocols: list[tuple[float, float, float]]

        def _contrast_inputs(self, batch: Any) -> dict[str, Any]: ...

        def _losses_of(self, pred: Any, observed: Any, batch: Any) -> dict[str, Any]: ...

    def train_step(
        self,
        batch: Any,
        epoch: int,
        input_batch: torch.Tensor | None = None,
        target_batch: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """With ``scan_agent``, the policy's updates on one batch of episodes."""
        if self._agent is None:
            return super().train_step(batch, epoch, input_batch, target_batch, **kwargs)
        return self._agent.step_configs(batch)

    def declared_metric_keys(self) -> frozenset[str]:
        keys = super().declared_metric_keys()
        if self._agent is None:
            return keys
        own = {"policy_loss", "agent_error", "agent_return", "agent_seconds"}
        return keys | own | ({"agent_mapper_loss"} if self._agent.agent.joint else set())

    def strategy_state_dict(self) -> dict[str, Any]:
        state = super().strategy_state_dict()
        if self._agent is not None:
            state["agent_optimizer"] = self._agent_optimizer.state_dict()
        return state

    def load_strategy_state_dict(
        self, state: dict[str, Any] | None, *, load_optimizer: bool = True
    ) -> None:
        super().load_strategy_state_dict(state, load_optimizer=load_optimizer)
        if self._agent is not None and state and load_optimizer:
            self._agent_optimizer.load_state_dict(state["agent_optimizer"])

    @torch.no_grad()
    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if self._course is not None:
            return self._course.score(batch_data, kwargs.get("batch_idx"))
        if self._agent is not None:
            return score_batch(self._agent, batch_data, kwargs.get("batch_idx"))
        names = [n for n in self._mp_cfg.parameters if n in MAP_UNITS]
        observed = read_batch_field(batch_data, "observed_contrasts")
        # Under partial_truth a batch without a map's truth is scored on the rest.
        partial = getattr(self._mp_cfg, "partial_truth", False)
        if observed is None or (not partial and any(lookup(batch_data, n) is None for n in names)):
            return super().validation_step(
                input_batch, target_batch, batch_data=batch_data, **kwargs
            )
        generator = self.env.generator
        generator.eval()
        try:
            maps = generator(observed, **self._contrast_inputs(batch_data))
            if (writer := self._test_session_writer) is not None:
                export_outputs(writer, self._mp_cfg, maps, batch_data, kwargs.get("batch_idx"))
            losses = self._losses_of(maps, observed, batch_data)
            policies = (
                score_policies(self, observed, batch_data)
                if getattr(self._mp_cfg, "scan_policy", None) is not None
                else {}
            )
        finally:
            generator.train()
        table = read_batch_field(batch_data, "acquisition_params")
        handed = getattr(self, "_session_protocols", None)
        if handed is not None and handed != protocols_of(table):
            raise ValueError(
                f"the network was handed the protocols {handed}, this batch has "
                f"{protocols_of(table)}"
            )
        present = contrast_present(batch_data, observed.device)
        fit = fit_batch(observed.float(), table, present)
        truth = {n: require(batch_data, n) for n in names if lookup(batch_data, n) is not None}
        mask = map_mask(batch_data, next(iter(truth.values()), observed[:, :1]))
        out: dict[str, Any] = {"val_loss": losses["loss_total"], **policies}
        further = getattr(self._mp_cfg, "universal", None)
        for key, value in losses.items() if further is not None else ():
            out[f"val_{key}"] = value
        out.update(verification(self, maps, batch_data))
        if "synthesis" in maps:  # the network's requested-contrast output
            term = self._mp_cfg.universal.synthesis
            out["val_contrast_nmse"] = contrast_nmse(term, maps, batch_data, mask)
        for name in truth:
            held = item_weights(batch_data, mask, name, f"{name}_ms")
            # A host read in validation, and only for a batch that carries has_<name> flags.
            if held is not mask and not held.any():
                absent = NotApplicableSample(NotApplicableReason.NO_GROUND_TRUTH_IN_BATCH)
                columns = ["error", *(["z"] if log_var_of(maps, name) is not None else [])]
                out.update({f"val_{name}_{c}": absent for c in columns})
                out[f"val_fit_{name}_error"] = absent
                continue
            out[f"val_{name}_error"] = log_error(require(maps, name), truth[name], name, held)
            # Empty for a session the spin echo equation cannot be fitted to.
            out[f"val_fit_{name}_error"] = (
                log_error(require(fit, name), truth[name], name, held)
                if fit
                else NotApplicableSample(NotApplicableReason.MISSING_MEASUREMENT_CONTEXT)
            )
            if (log_var := log_var_of(maps, name)) is not None:
                found = log_of(require(maps, name), name)
                z = shared_metric("absolute_z_score", found.device)(
                    found,
                    log_of(truth[name], name),
                    std=map_std(log_var, self._mp_cfg.likelihood),
                )
                out[f"val_{name}_z"] = shared_loss("weighted_residual_mean")(z, held)
        if "segmentation" in self._mp_cfg.parameters and (
            (lesion := lookup(batch_data, "segmentation")) is not None
        ):
            keep = item_weights(batch_data, torch.ones_like(lesion), "segmentation", "lesion_mask")
            self._count_lesion(maps["segmentation"], lesion, keep > 0)
        probe = getattr(self, "_condition_probe", None)
        if probe is not None and len(truth) == len(names):
            # The condition score needs a baseline; a session without a fit has one constant.
            fit = fit or {n: torch.full_like(truth[n], MAP_UNITS[n]) for n in names}
            probe.observe(
                prediction=log_maps(maps, names, mask),
                input_batch=log_maps(fit, names, mask),
                target=log_maps(truth, names, mask),
                batch_data=batch_data,
                batch_index=kwargs.get("batch_idx"),
                maps={
                    name: {
                        "prediction": require(maps, name),
                        "input_batch": require(fit, name),
                        "target": truth[name],
                    }
                    for name in names
                },
            )
        return out

    @property
    def exports_session_outputs(self) -> bool:
        return getattr(self._mp_cfg, "universal", None) is not None

    def _count_lesion(
        self, logits: torch.Tensor, target: torch.Tensor, keep: torch.Tensor | None = None
    ) -> None:
        found, true = logits > 0, target > 0.5
        if keep is not None:
            found, true = found & keep, true & keep
        counts = torch.stack([(found & true).sum(), found.sum(), true.sum()])
        self._lesion_counts = getattr(self, "_lesion_counts", 0) + counts

    def reset_validation_metrics(self) -> None:
        super().reset_validation_metrics()
        self._lesion_counts = 0
        if self._agent is not None:
            self._agent.reset()
        if self._course is not None:
            self._course.reset()

    def finalize_validation(self) -> dict[str, float]:
        """Adds the lesion Dice over every voxel of the pass."""
        out = dict(super().finalize_validation())
        counts = getattr(self, "_lesion_counts", 0)
        # Every rank gathers, also one whose share held no lesion label.
        held = sum_over_data_ranks({"lesion": counts} if isinstance(counts, torch.Tensor) else {})
        if held:
            both, found, true = held["lesion"]
            if true:  # a pass without a lesion has no Dice
                out["val_lesion_dice"] = 2 * both / (found + true)
        return out if self._course is None else {**out, **self._course.finalize()}
