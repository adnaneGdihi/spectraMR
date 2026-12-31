"""Write module weights changed outside the optimizer into DeepSpeed's ZeRO master copy.

ZeRO steps a private fp32 copy of the weights and overwrite the module's with it, so an
in-place edit of ``param.data`` lasts only until the next ``engine.step()``.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch


def write_to_zero_master(params: Iterable[torch.nn.Parameter]) -> int:
    """Copy each parameter's current value into the ZeRO master weights.

    A parameter ZeRO holds no fragment of on this rank, or does not manage at all (stage 0,
    no DeepSpeed), is left alone. Call it between ``engine.step()`` calls on every rank.

    Returns:
        Number of parameters whose fragment was written on this rank.
    """
    # Stages 1 and 2 map a parameter to its fragment; stage 3 marks it with an id.
    mapped = [
        p for p in params if getattr(p, "_hp_mapping", None) is not None or hasattr(p, "ds_id")
    ]
    if not mapped:
        return 0
    from deepspeed.utils import safe_set_full_fp32_param

    for param in mapped:
        safe_set_full_fp32_param(param, param.detach())
    return len(mapped)
