"""Noise2Noise self-supervised denoising strategy.

For a squared loss and a target whose noise is zero-mean and independent of the input,
``E||f(y1) - y2||^2 = E||f(y1) - x||^2 + E||n2||^2``: the supervised minimiser without a clean
target (Lehtinen et al., ICML 2018). The M4Raw loader publishes a repetition stack
(``data.n2n_pairing``) whose slot 0 is the input; the target comes from the other slots or, under
a split ``target_mode``, both halves are split from slot 0 here (``mixins/repetition_split.py``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import torch

from spectramr.config.schemas.enums import LifecycleStage, Regime, Task
from spectramr.core.module_utils import unwrap_model
from spectramr.data.batch_fields import batch_tensor
from spectramr.infrastructure.builders.warm_start import resolve_warm_start
from spectramr.infrastructure.checkpointing.restore import weights
from spectramr.models.capabilities import StrategyCapabilities

from .base import BaseTrainingStrategy
from .mixins.model_validation import ModelValidationMixin
from .mixins.reconstruction import ReconstructionMixin, _as_aux_mapping
from .mixins.repetition_split import RepetitionSplit
from .mixins.solve_report import SolveReportMixin
from .mixins.validation_context import alternate_input, fold_depth
from .reconstruction import ReconstructionStepMixin

#: The batch key the loader publishes the stack under (``m4raw_dataset.REPETITION_STACK_KEY``).
_STACK_KEY = "kspace_reps"

#: Pairings this strategy implements; the schema validates the YAML against the same set.
_PAIRINGS = frozenset(
    {"random_pair", "one_vs_rest_mean", "ordered", "kernel_source", "direction_pair"}
)

#: Under ``direction_pair`` the model trains on slots 1 and 2 beside the input.
_PAIR_KEY = "repetition_pair"
_DIRECTION_METRICS = frozenset({"val_rep_direction_captured", "val_rep_direction_total"})

#: Under ``kernel_source`` the model reads slot 1 beside the input and is scored on slot 2.
_KERNEL_KEY = "kernel_source"


def pair_from_stack(
    input_batch: torch.Tensor,
    stack: torch.Tensor,
    pairing: str,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """The training target for ``input_batch`` drawn from its repetition stack.

    Args:
        input_batch: ``[B, C, ...]``, equal to slot 0 of the stack.
        stack: ``[B, N * C, ...]``, the loader's slots concatenated on the channel axis.
        pairing: ``random_pair`` (one other slot per sample, uniformly),
            ``one_vs_rest_mean`` (mean of the other slots), ``ordered`` (slot 1) or
            ``kernel_source`` (slot 2; slot 1 is the repetition the model reads) or
            ``direction_pair`` (slot 1; the model is also handed slots 1 and 2).
        generator: Optional RNG for ``random_pair``.

    Returns:
        ``[B, C, ...]`` target, never slot 0.
    """
    if pairing not in _PAIRINGS:
        raise ValueError(f"Unknown n2n pairing {pairing!r}; valid: {sorted(_PAIRINGS)}")
    channels = input_batch.shape[1]
    if stack.shape[1] % channels:
        raise ValueError(
            f"repetition stack has {stack.shape[1]} channels, not a multiple of the "
            f"input's {channels}"
        )
    n_slots = stack.shape[1] // channels
    if n_slots < 2:
        raise ValueError("Noise2Noise needs at least two slots in the repetition stack")
    slots = stack.reshape(stack.shape[0], n_slots, channels, *stack.shape[2:])
    return _TARGET_BY_PAIRING[pairing](slots[:, 1:], n_slots, pairing, generator)


def _ordered(others: torch.Tensor, n_slots: int, pairing: str, generator: Any) -> torch.Tensor:
    if n_slots != 2:
        raise ValueError(f"'ordered' expects the two halves of a split, got {n_slots} slots")
    return others[:, 0]


def _third_rep(others: torch.Tensor, n_slots: int, pairing: str, generator: Any) -> torch.Tensor:
    if n_slots < 3:
        raise ValueError(
            f"{pairing!r} needs three repetitions (the input and two others), "
            f"got {n_slots} slots; use a manifest of three-repetition groups"
        )
    return others[:, 1] if pairing == "kernel_source" else others[:, 0]


def _random_other(others: torch.Tensor, n_slots: int, pairing: str, generator: Any) -> torch.Tensor:
    pick = torch.randint(
        0, n_slots - 1, (others.shape[0],), device=others.device, generator=generator
    )
    index = pick.view(-1, 1, *([1] * (others.dim() - 2))).expand(-1, 1, *others.shape[2:])
    return others.gather(1, index).squeeze(1)


#: The target per ``data.n2n_pairing``, from the slots other than the input.
_TARGET_BY_PAIRING: dict[str, Callable[[torch.Tensor, int, str, Any], torch.Tensor]] = {
    "ordered": _ordered,
    "kernel_source": _third_rep,
    "direction_pair": _third_rep,
    "one_vs_rest_mean": lambda others, *_: others.mean(dim=1),
    "random_pair": _random_other,
}


class NoiseToNoiseStrategy(
    ReconstructionStepMixin,
    SolveReportMixin,
    ModelValidationMixin,
    ReconstructionMixin,
    BaseTrainingStrategy,
):
    """Noise2Noise denoising: the reconstruction step on a target drawn from a repetition stack.

    The forward path, losses and validation are the shared reconstruction step;
    this class owns only how the training target is formed (``data.n2n_pairing``).
    Validation scores against the loader's ``val_target_mode`` reference.
    """

    inference_family: ClassVar[str | None] = "reconstruction"

    forwards_loss_components: ClassVar[bool] = True
    _ZF_BASELINE_METRICS: ClassVar[tuple[str, ...]] = (
        *ModelValidationMixin._ZF_BASELINE_METRICS,
        *ModelValidationMixin._ZF_OBJECT_METRICS,
    )
    parallel_compat = frozenset({"replicated", "sharded"})
    inline_losses: ClassVar[frozenset[str] | None] = frozenset()
    folds_image_losses: ClassVar[bool | None] = True
    #: Every built entry goes to the loss computer as ``losses_dict``, whatever its list.
    folded_loss_lists: ClassVar[frozenset[str] | None] = frozenset(
        {"image_losses", "kspace_losses", "complex_losses", "latent_losses"}
    )
    validates_on_batch_context: ClassVar[bool] = False
    capabilities: ClassVar[StrategyCapabilities] = StrategyCapabilities(
        paradigm="n2n",
        workflows=frozenset({Regime.STRUCTURAL}),
        tasks=frozenset({Task.DENOISING}),
        emitted_metrics=_DIRECTION_METRICS,
        lifecycle_stage=LifecycleStage.OBJECTIVE,
    )

    def _setup_strategy_specific_components(self) -> None:
        """Read the pairing; a Noise2Noise run without a repetition stack has no target."""
        pairing = self.config.data.n2n_pairing
        if pairing not in _PAIRINGS:
            raise ValueError(
                "NoiseToNoiseStrategy needs data.n2n_pairing in "
                f"{sorted(_PAIRINGS)}, got {pairing!r}: the loader serves the "
                "repetition stack this strategy pairs from only when it is set."
            )
        self.n2n_pairing: str = pairing
        self._split, self._split_pass = RepetitionSplit.declared(self.config.data), 0
        if pairing == "direction_pair":
            self._load_frozen_mean()
        if self.logging_service:
            self._log_config_features(self.logging_service)

    def _prepare_batch_context(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, **kwargs: Any
    ) -> dict[str, Any]:
        """Under ``kernel_source``, add the repetition the model reads its kernel from."""
        context = super()._prepare_batch_context(input_batch, target_batch, **kwargs)
        if self.n2n_pairing == _KERNEL_KEY:
            context[_KERNEL_KEY] = self._kernel_source(kwargs.get("batch"), input_batch)
        if self.n2n_pairing == "direction_pair":
            raw = _as_aux_mapping(kwargs.get("batch")) if kwargs.get("batch") is not None else {}
            stack = batch_tensor(raw, _STACK_KEY)
            if stack is not None:
                channels = input_batch.shape[1]
                context[_PAIR_KEY] = stack[:, channels : 3 * channels].to(
                    input_batch.device, non_blocking=True
                )
        return context

    def _direction_head(self) -> Any:
        head = unwrap_model(self.env.generator)
        if not callable(getattr(head, "direction_report", None)):
            raise ValueError(
                "n2n_pairing 'direction_pair' trains posterior directions and needs "
                f"model_type posterior_direction_head, got {type(head).__name__}"
            )
        return head

    def _load_frozen_mean(self) -> None:
        """Load the trained mean the directions describe; a random mean is never trained on."""
        head = self._direction_head()
        checkpoint = resolve_warm_start(self.config.model).mean_checkpoint
        if not checkpoint:
            raise ValueError(
                "posterior_direction_head needs model.warm_start.mean_checkpoint, the "
                "checkpoint of the trained Noise2Noise arm whose error it describes."
            )
        weights(checkpoint, "generator", head.mean_net, policy="exact")

    def _direction_metrics(
        self, input_batch: torch.Tensor, target_batch: torch.Tensor, batch_data: Any
    ) -> dict[str, float]:
        """Captured and total error energy from ``input_alt`` and the third repetition.

        The third repetition is ``2 * target - input_alt``, which holds only when the
        reference is the mean of exactly those two (groups of three).
        """
        x = fold_depth(input_batch)[0]
        target = fold_depth(target_batch)[0]
        second = alternate_input(batch_data, x)
        if second is None or target.shape != x.shape:
            raise ValueError(
                "direction metrics need `input_alt` and a k-space reference in the input's "
                "layout: set data.emit_alternate_input: true and val_target_mode "
                "phase_aligned_mean."
            )
        second = second.to(x.device)
        return self._direction_head().direction_report(x, second, 2.0 * target - second)

    def _kernel_source(self, batch: Any, input_batch: torch.Tensor) -> torch.Tensor:
        """Slot 1 of the training stack, or the validation split's ``input_alt``."""
        raw = _as_aux_mapping(batch) if batch is not None else {}
        stack = batch_tensor(raw, _STACK_KEY)
        if stack is not None:
            channels = input_batch.shape[1]
            source = stack[:, channels : 2 * channels]
        else:
            source = alternate_input(batch, input_batch)
        if source is None or source.shape != input_batch.shape:
            raise ValueError(
                "n2n_pairing 'kernel_source' found no second repetition in the batch: the "
                "training split needs the repetition stack and validation needs "
                "data.emit_alternate_input: true."
            )
        return source.to(input_batch.device, non_blocking=True)

    def validation_step(
        self,
        input_batch: torch.Tensor,
        target_batch: torch.Tensor,
        *,
        batch_data: Any = None,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Hand the validation forward the kernel source the training forward had."""
        if self.n2n_pairing == _KERNEL_KEY and kwargs.get("batch_context") is None:
            # A generator that owns a DC layer gets the batch's measurement and mask, as in training.
            context = self.validation_batch_context(input_batch, target_batch, batch_data)
            if context is None:
                context = {"use_dc": False, "measured_kspace": None}
            context[_KERNEL_KEY] = self._kernel_source(batch_data, input_batch)
            kwargs["batch_context"] = context
        metrics = super().validation_step(
            input_batch, target_batch, batch_data=batch_data, **kwargs
        )
        if self.n2n_pairing == "direction_pair":
            metrics.update(self._direction_metrics(input_batch, target_batch, batch_data))
        return metrics

    def _alternate_validation_context(
        self, batch_context: dict[str, Any], alternate: torch.Tensor
    ) -> dict[str, Any]:
        """Refuse the second-repetition forward: that repetition is the kernel source."""
        if self.n2n_pairing == _KERNEL_KEY:
            raise ValueError(
                "Metrics that forward `input_alt` (rep_variance, bias_squared, nex_equivalent, "
                "band_*) are undefined under n2n_pairing 'kernel_source': the model already "
                "read that repetition. Score with rep_heldout_error."
            )
        return super()._alternate_validation_context(batch_context, alternate)

    def _unpack_batch(self, batch: Any) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Input and target from the stack (split here under a split target), else the loader's
        ``input``/``target``, which is what the validation split serves."""
        # The loop hands a TrainingBatch, which parks the stack in ``metadata``.
        if isinstance(batch, dict):
            source, raw_input = batch, batch.get("input")
        else:
            source, raw_input = getattr(batch, "metadata", None), getattr(batch, "input", None)
        if isinstance(source, dict) and _STACK_KEY in source:
            input_batch = batch_tensor({"input": raw_input}, "input")
            stack = batch_tensor(source, _STACK_KEY)
            if input_batch is None or stack is None:
                raise ValueError("Noise2Noise batch carries a repetition stack but no input tensor")
            if self._split is not None:  # a split target_mode: the halves are made here
                width = input_batch.shape[1]
                return self._split.pair(stack, width, batch, source, pass_index=self._split_pass)
            return input_batch, pair_from_stack(input_batch, stack, self.n2n_pairing)
        return super()._unpack_batch(batch)

    def on_epoch_start(self, epoch: int) -> None:
        super().on_epoch_start(epoch)
        self._split_pass = int(epoch)
