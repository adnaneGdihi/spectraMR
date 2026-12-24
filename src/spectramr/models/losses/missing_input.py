"""One contract for a loss term whose input never arrives.

A declared term that returns zero trains the arm without it and reports nothing. In
training the term raises; evaluation and an explicit per-instance opt-out keep the zero.
"""

from __future__ import annotations

import torch
from torch import nn

__all__ = ["refuse_missing_in_training", "zero_or_raise"]


def refuse_missing_in_training(module: nn.Module, *, missing: str, opt_out: str) -> None:
    """Raise when ``module`` is training without the input that defines its term."""
    if module.training and not getattr(module, opt_out, False):
        raise ValueError(
            f"{type(module).__name__}: {missing}, so this term would not act for the "
            f"whole run. Provide it, drop the term, or set `{opt_out} = True` on the loss "
            "for a run that deliberately lacks it."
        )


def zero_or_raise(
    module: nn.Module, reference: torch.Tensor, *, missing: str, opt_out: str
) -> torch.Tensor:
    """Return a zero on ``reference``'s device, or raise when ``module`` is training."""
    refuse_missing_in_training(module, missing=missing, opt_out=opt_out)
    return torch.zeros((), device=reference.device)
