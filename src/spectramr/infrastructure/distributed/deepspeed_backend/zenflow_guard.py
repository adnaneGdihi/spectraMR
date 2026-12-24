"""Refuse ZenFlow under ZeRO-3 for a model whose weights it cannot transpose.

DeepSpeed's ZeRO-3 ZenFlow prologue calls ``p.data.t()`` on every parameter that is not
1-D, and ``Tensor.t`` accepts at most two dimensions, so a convolution kernel fails inside
``deepspeed.initialize`` with a message that names neither ZenFlow nor the parameter.
"""

from __future__ import annotations

from typing import Any


def refuse_zenflow_on_conv_weights(config: dict[str, Any], model: Any) -> None:
    """Raise when ``config`` runs ZenFlow at ZeRO-3 on a model with a >2-D parameter.

    Raises:
        ValueError: names the first such parameters and the settings that work.
    """
    zero = config.get("zero_optimization", {})
    if zero.get("stage") != 3 or zero.get("zenflow") is None:
        return
    # Frozen parameters count: the prologue walks every parameter of the module.
    bad = [f"{n} {tuple(p.shape)}" for n, p in model.named_parameters() if p.dim() > 2]
    if bad:
        shown = ", ".join(bad[:3]) + (f" (+{len(bad) - 3} more)" if len(bad) > 3 else "")
        raise ValueError(
            "ZenFlow under ZeRO-3 supports only 1-D and 2-D weights, and this model has "
            f"{shown}. Set parallel.deepspeed.zenflow.enabled: false (ZeRO-3 with "
            "offload_optimizer: cpu still works), or use parallel.deepspeed.zero_stage: 2."
        )
