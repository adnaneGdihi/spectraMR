"""Anchored L2 parameter penalty: EWC and L2-SP as one loss (SPEC-LIFECYCLE-001 F5, F6).

``(weight / 2) * sum_i F_i * (theta_i - theta*_i)^2`` over the trainable parameters, with ``F_i``
the source Fisher (``importance="fisher"``) or 1 (``importance="uniform"``, L2-SP). theta* is a
snapshot of the trainable parameters taken after transfer-init. Like ``LipschitzSpectralPenalty``
it is a parameter penalty: it needs the live module via ``model=`` and is applied by a caller
that owns the module, never from a YAML ``losses`` block.

Cost class: per step on device, one foreach pass over the trainable parameters, no host sync.
"""

from collections.abc import Collection, Mapping
from typing import Literal

import torch
from torch import nn

from spectramr.models.losses.registry import register_loss

__all__ = ["AnchoredL2Penalty"]

Importance = Literal["fisher", "uniform"]
_IMPORTANCES = ("fisher", "uniform")


@register_loss(name="anchored_l2", domain="agnostic")
class AnchoredL2Penalty(nn.Module):
    """Quadratic pull of the trainable parameters toward their post-transfer-init snapshot."""

    def __init__(self, importance: Importance, weight: float) -> None:
        super().__init__()
        if importance not in _IMPORTANCES:
            raise ValueError(f"importance must be one of {_IMPORTANCES}, got {importance!r}")
        if not weight > 0:
            raise ValueError(f"weight must be > 0, got {weight}")
        self.importance = importance
        self.weight = float(weight)
        self.anchor: dict[str, torch.Tensor] = {}
        self.fisher: dict[str, torch.Tensor] = {}

    def _apply(self, fn, *args, **kwargs):
        # The anchor and Fisher are plain dicts (names contain dots, so not buffers): follow .to().
        out = super()._apply(fn, *args, **kwargs)
        self.anchor = {n: fn(t) for n, t in self.anchor.items()}
        self.fisher = {n: fn(t) for n, t in self.fisher.items()}
        return out

    def bind(
        self,
        model: nn.Module,
        fisher: Mapping[str, torch.Tensor] | None = None,
        names: Collection[str] | None = None,
    ) -> None:
        """Snapshot the trainable parameters of ``model`` (call AFTER transfer-init) as theta*.

        ``names`` restricts the anchor to those parameters (the ones the parent carries); the
        rest are unpenalised. ``importance="fisher"`` needs ``fisher`` and raises when it is None
        or lacks an anchored parameter; a Fisher key naming another parameter is ignored.
        """
        keep = None if names is None else set(names)
        trainable = {
            n: p
            for n, p in model.named_parameters()
            if p.requires_grad and (keep is None or n in keep)
        }
        if not trainable:
            raise ValueError("AnchoredL2Penalty.bind: no trainable parameter to anchor")
        if self.importance == "fisher":
            if fisher is None:
                raise ValueError("importance='fisher' needs a Fisher diagonal; bind() got none")
            missing = [n for n in trainable if n not in fisher]
            if missing:
                raise ValueError(f"Fisher has no entry for trainable parameters {missing}")
            bad = [n for n, p in trainable.items() if fisher[n].shape != p.shape]
            if bad:
                raise ValueError(f"Fisher shape differs from the parameter for {bad}")
            self.fisher = {n: fisher[n].detach().clone().to(p) for n, p in trainable.items()}
        else:
            self.fisher = {}
        self.anchor = {n: p.detach().clone() for n, p in trainable.items()}

    def forward(self, *, model: nn.Module) -> torch.Tensor:
        """Return the penalty as a 0-d tensor with a gradient path to ``model``'s parameters."""
        if not self.anchor:
            raise RuntimeError("AnchoredL2Penalty.forward called before bind()")
        named = [(n, p) for n, p in model.named_parameters() if n in self.anchor and p.requires_grad]
        if len(named) != len(self.anchor):
            gone = sorted(set(self.anchor) - {n for n, _ in named})
            raise ValueError(f"anchored parameters {gone} are no longer trainable in the model")
        params = [p for _, p in named]
        diff = torch._foreach_sub(params, [self.anchor[n] for n, _ in named])
        sq = torch._foreach_mul(diff, diff)
        if self.importance == "fisher":
            sq = torch._foreach_mul(sq, [self.fisher[n] for n, _ in named])
        return 0.5 * self.weight * torch.stack([t.sum() for t in sq]).sum()
