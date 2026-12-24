"""One batch's validation step, dispatched on the strategy's `validation_step` signature."""

from typing import Any

from spectramr.pipelines.training.validation.staging import select_validation_extra_fields
from spectramr.pipelines.validation_evidence import VALIDATION_FAILURE_SENTINEL


def make_validation_call(vp, strategy):
    _vs_params = vp._vs_params

    def _validation_call(val_batch, _val_input, _val_target, i):
        """One batch's validation step, shared by the in-distribution and held-out calls."""
        # Dispatch on the validation_step signature resolved once before the loop:
        # A (input_batch, target_batch, **kwargs), B (batch[, batch_idx]),
        # C (batch, input_batch=None, target_batch=None).
        if (
            _val_input is not None
            and _val_target is not None
            and len(_vs_params) >= 3  # self + 2 positional
            and "target_batch" in _vs_params
            and "batch" not in _vs_params[:2]  # exclude Pattern C
        ):
            # Per-sample fields (b0_map, b1_map, trajectory_*, field_strength[_target],
            # contrast_id) go only to a step that declares them and only when the batch
            # carries them; select_validation_extra_fields owns that gate.
            _vs_extra: dict[str, Any] = {"batch_idx": i}
            _vs_extra.update(select_validation_extra_fields(val_batch, _vs_params))
            metrics = strategy.validation_step(_val_input, _val_target, **_vs_extra)
        elif "batch" in _vs_params or "val_batch" in _vs_params:
            if "input_batch" in _vs_params:
                metrics = strategy.validation_step(
                    val_batch,
                    input_batch=_val_input,
                    target_batch=_val_target,
                )
            elif "batch_idx" in _vs_params:
                metrics = strategy.validation_step(val_batch, batch_idx=i)
            else:
                metrics = strategy.validation_step(val_batch)
        else:
            if _val_input is not None and _val_target is not None:
                metrics = strategy.validation_step(_val_input, _val_target)
            else:
                metrics = strategy.validation_step(val_batch, batch_idx=i)
        # A strategy that could not produce a prediction returns the sentinel instead of
        # raising; it is a failed batch, not a scored one (#2750 counts every failure).
        if isinstance(metrics, dict) and VALIDATION_FAILURE_SENTINEL in metrics:
            raise RuntimeError(
                f"validation_step returned the failure sentinel "
                f"{VALIDATION_FAILURE_SENTINEL!r} for batch {i}: the strategy produced "
                "no prediction to score."
            )
        return metrics

    return _validation_call
