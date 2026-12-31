"""The fused EMA blend: ``shadow <- lerp(shadow, live, 1 - decay)`` over matched state-dict keys."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from spectramr.infrastructure.optimization.ema_errors import EMAKeyMismatchError


def _live_state(module: nn.Module) -> dict[str, torch.Tensor]:
    """``module.state_dict()``'s tensors, read from the module tree without its overhead.

    A module that customises its state dict (a save hook, or an overridden method) is
    read through ``state_dict()`` itself, so its keys keep the form it declares.
    """
    state: dict[str, torch.Tensor] = {}
    for prefix, sub in module.named_modules(remove_duplicate=False):
        kind = type(sub)
        if (
            sub._state_dict_hooks
            or sub._state_dict_pre_hooks
            or kind.state_dict is not nn.Module.state_dict
            or kind._save_to_state_dict is not nn.Module._save_to_state_dict
            or kind.get_extra_state is not nn.Module.get_extra_state
        ):
            return module.state_dict()
        dot = f"{prefix}." if prefix else ""
        for name, param in sub._parameters.items():
            if param is not None:
                state[dot + name] = param
        for name, buf in sub._buffers.items():
            if buf is not None and name not in sub._non_persistent_buffers_set:
                state[dot + name] = buf
    return state


def blend_shadow(shadow: nn.Module, model: nn.Module, decay: float) -> None:
    """Blend ``model``'s state into ``shadow`` in place at the given effective ``decay``."""
    from spectramr.infrastructure.distributed.tensor_parallel import (
        tensor_parallel_local_state,
    )

    # Local state: a tensor-parallel shadow is split like the live model, so the
    # blend is slice against slice, without gathering every split weight per step.
    with torch.no_grad(), tensor_parallel_local_state():
        msd = _live_state(model)
        esd = _live_state(shadow)
        # Blend in fused ``_foreach_lerp_`` batches instead of two kernel
        # launches per tensor. A Scalene profile of
        # experiment_11_attention_none charged this update ~18 s over 300
        # steps: the work is trivial per tensor, so the cost was launch
        # overhead proportional to the parameter COUNT. Buckets key on both
        # dtypes as well as device because ``_foreach_*`` needs a uniform
        # bucket, and a mixed-precision shadow legitimately pairs an fp32
        # ``ema_v`` with an fp16 ``model_v``. The lists are rebuilt each
        # call rather than cached, so a ``load_state_dict(assign=True)`` or
        # module rebuild can never leave us blending a stale tensor.
        buckets: dict[Any, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
        # Counted here rather than by intersecting the two key sets, so the
        # guard below costs one host-side int increment per tensor instead
        # of building a set every step (non-negotiable 9). Counting also
        # keeps the check live: a cached first-call result would miss a
        # model that gains a wrapper mid-run.
        matched = 0
        for k, ema_v in esd.items():
            if k in msd:
                matched += 1
                model_v = msd[k]
                # Reconcile device: a memory-saving CPU-EMA / GPU-model config
                # (or the reverse) would otherwise raise a device-mismatch in
                # the in-place ops below. Move the live value onto the shadow's
                # device before blending.
                if model_v.device != ema_v.device:
                    model_v = model_v.to(ema_v.device)

                if not ema_v.dtype.is_floating_point:
                    # For non-float (LongTensor buffers etc), just copy
                    ema_v.copy_(model_v)
                elif ema_v.dtype is model_v.dtype:
                    # Nor can FSDP's sharded parameters and its plain buffers.
                    kind = (ema_v.device, ema_v.dtype, hasattr(ema_v, "device_mesh"))
                    shadows, lives = buckets.setdefault(kind, ([], []))
                    shadows.append(ema_v)
                    lives.append(model_v)
                else:
                    # Mixed dtypes cannot share a foreach bucket; keep the
                    # per-tensor blend, which upcasts as it always did.
                    ema_v.mul_(decay).add_(model_v, alpha=1.0 - decay)
        if esd and matched == 0:
            raise EMAKeyMismatchError(
                f"EMA shadow and live model share no state-dict keys, so this "
                f"update would blend 0 of {len(esd)} tensors and raise nothing. "
                f"Shadow key example: {next(iter(esd), '<empty>')!r}; live key "
                f"example: {next(iter(msd), '<empty>')!r}. The live model is "
                f"wrapped and the shadow is not — unwrap it with "
                f"spectramr.core.module_utils.unwrap_model before calling update()."
            )
        # ``lerp_(a, b, w) == (1 - w) * a + w * b``, so ``w = 1 - decay``
        # reproduces ``mul_(decay).add_(live, alpha=1 - decay)``. It is one
        # fused op rather than two, so results may differ in the last ulp --
        # compare EMA weights with a tolerance, never bitwise.
        for shadows, lives in buckets.values():
            torch._foreach_lerp_(shadows, lives, 1.0 - decay)
