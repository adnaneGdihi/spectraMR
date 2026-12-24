"""Streaming weight mean for SWA and soups (SPEC-LIFECYCLE-001 C2, C3)."""

import copy
from collections.abc import Mapping

import torch
from torch import nn


def _lerp_into(
    dst: Mapping[str, torch.Tensor], other: Mapping[str, torch.Tensor], weight: float
) -> None:
    """In-place ``dst += weight * (other - dst)`` over the float entries, one fused foreach call."""
    floats = [k for k, v in dst.items() if v.is_floating_point()]
    if floats:
        src = [other[k].to(device=dst[k].device, dtype=dst[k].dtype) for k in floats]
        torch._foreach_lerp_([dst[k] for k in floats], src, weight)


def blend_states(
    base: Mapping[str, torch.Tensor], other: Mapping[str, torch.Tensor], weight: float
) -> dict[str, torch.Tensor]:
    """``(1 - weight) * base + weight * other`` as new tensors; non-float entries keep ``base``.

    SPEC-LIFECYCLE-001 C3. One fused foreach lerp over every float tensor, no host sync.
    """
    if set(base) != set(other):
        diff = sorted(set(base) ^ set(other))
        raise KeyError(f"cannot blend states with different keys: {diff[:5]}")
    out = {k: v.detach().clone() for k, v in base.items()}
    _lerp_into(out, other, weight)
    return out


class WeightAverager:
    """Running mean of state dicts held in one module."""

    def __init__(self, template: nn.Module) -> None:
        """Deep-copy ``template`` once; the copy is the accumulator.

        SPEC-LIFECYCLE-001 C2. Host-side, once per operation.
        """
        self._module = copy.deepcopy(template)
        self._n = 0

    def add(self, state: Mapping[str, torch.Tensor]) -> None:
        """Fold ``state`` in at weight ``1 / (n + 1)``, so ``module`` is the mean of all added states.

        SPEC-LIFECYCLE-001 C2. One fused foreach lerp per call, no host sync; a key mismatch
        raises, and non-float buffers keep the first state's value.
        """
        mine = self._module.state_dict()
        if set(mine) != set(state):
            raise KeyError(f"state keys differ from the module's: {sorted(set(mine) ^ set(state))[:5]}")
        with torch.no_grad():
            if self._n == 0:
                for k, v in mine.items():
                    v.copy_(state[k])
            else:
                _lerp_into(mine, state, 1.0 / (self._n + 1))
        self._n += 1

    @property
    def module(self) -> nn.Module:
        """The accumulator holding the mean so far."""
        return self._module

    @property
    def n(self) -> int:
        """How many states were added."""
        return self._n
