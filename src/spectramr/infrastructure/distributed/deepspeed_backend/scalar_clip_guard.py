"""Refuse the one DeepSpeed configuration that cannot clip a 0-dim parameter.

Without ZeRO, fp16, bf16 or AMP, ``DeepSpeedEngine._take_model_step`` clips through
``deepspeed.runtime.utils.clip_grad_norm_``, which scales every gradient in place by a
``[1]``-shaped coefficient. A 0-dim gradient cannot be broadcast to ``[1]`` in place, so
the first optimizer step raises ``output with shape [] doesn't match the broadcast shape
[1]`` after the allocation and the model build have been paid for (DeepSpeed 0.19.6).
"""

from __future__ import annotations

from typing import Any

__all__ = ["refuse_scalar_params_under_fp32_clipping"]


def _clips_unflattened(config: dict[str, Any]) -> bool:
    if not float(config.get("gradient_clipping") or 0.0) > 0.0:
        return False
    if int(config.get("zero_optimization", {}).get("stage", 0) or 0) > 0:
        return False
    return not any(config.get(k, {}).get("enabled") for k in ("fp16", "bf16", "amp"))


def refuse_scalar_params_under_fp32_clipping(config: dict[str, Any], model: Any) -> None:
    """Raise when ``config`` would clip ``model``'s 0-dim trainable parameters unflattened.

    Raises:
        ValueError: gradient clipping is on at ZeRO stage 0 without fp16/bf16/AMP and the
            model has a trainable 0-dim parameter; names the parameters and the ways out.
    """
    if not _clips_unflattened(config):
        return
    scalars = [n for n, p in model.named_parameters() if p.requires_grad and p.dim() == 0]
    if scalars:
        shown = ", ".join(scalars[:5]) + (
            f" (+{len(scalars) - 5} more)" if len(scalars) > 5 else ""
        )
        raise ValueError(
            f"DeepSpeed at ZeRO stage 0 clips gradients with a [1]-shaped coefficient, which "
            f"cannot scale the 0-dim parameter(s) {shown} in place; the first optimizer step "
            "would raise. Use parallel.deepspeed.zero_stage >= 1, or set "
            "optimization.gradient.clip.enabled: false."
        )
