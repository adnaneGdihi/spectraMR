"""Hook applying the anchored penalty inside the generator closure (SPEC-LIFECYCLE-001 F5, F6).

``BaseTrainingStrategy.__init__`` builds it once (:meth:`ParameterPenaltyHook.for_strategy`) and
the base ``g_closure`` calls :meth:`ParameterPenaltyHook.apply`. A strategy that overrides
``train_step`` owns its own closure and is refused when ``training.fine_tune.anchor`` is declared.
"""

import logging
from pathlib import Path
from typing import Any

import torch
from torch import nn

from spectramr.config.schemas.training.fine_tune import AnchorSchema, FineTuneSchema
from spectramr.core.module_utils import unwrap_model
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.checkpointing.restore import read_op_state, read_part
from spectramr.models.losses.registry import create_loss

__all__ = ["ParameterPenaltyHook"]

logger = logging.getLogger(__name__)

LOG_KEY = "anchored_l2"
NAME_CAP = 16
FISHER_OP = "fisher_diagonal"
#: Transfer-init loads the parent's ``generator`` part, so the Fisher must belong to it.
ANCHOR_PART = "generator"


def _parent_overlap(
    model: nn.Module, parent_path: str | Path, require_all: bool
) -> tuple[list[str], dict[str, list[str]]]:
    """Trainable parameters the parent carries with the same shape, and the names it does not.

    A parameter the parent lacks keeps its random init after transfer-init, so anchoring it
    would pin it to noise: it is excluded (or refused under ``require_all``). Host-side, once.
    """
    parent = read_part(parent_path, ANCHOR_PART)
    names: list[str] = []
    report: dict[str, list[str]] = {"missing": [], "shape_mismatch": []}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n not in parent:
            report["missing"].append(n)
        elif tuple(parent[n].shape) != tuple(p.shape):
            report["shape_mismatch"].append(n)
        else:
            names.append(n)
    if require_all and (report["missing"] or report["shape_mismatch"]):
        raise ConfigurationError(
            f"training.fine_tune.anchor.require_all: parent {parent_path} lacks "
            f"{report['missing'][:NAME_CAP]} or reshapes {report['shape_mismatch'][:NAME_CAP]}"
        )
    if not names:
        raise ConfigurationError(
            f"training.fine_tune.anchor: no trainable parameter of {type(model).__name__} is "
            f"present with the same shape in the parent {parent_path}; nothing to anchor"
        )
    return names, report


class ParameterPenaltyHook:
    """Adds ``anchored_l2`` to the total loss and reports it detached."""

    def __init__(
        self, penalty: nn.Module, model: nn.Module, provenance: dict[str, Any] | None = None
    ) -> None:
        self.penalty = penalty
        self.model = model
        self.provenance = provenance or {}

    @classmethod
    def from_config(
        cls, model: nn.Module, anchor: AnchorSchema, *, parent_path: str | Path | None
    ) -> "ParameterPenaltyHook":
        """Build the penalty, bind it after transfer-init, and read the Fisher when asked.

        ``importance="fisher"`` reads ``read_op_state(parent_path, "fisher_diagonal")`` and raises
        naming ``parent_path`` when it holds none (never a silent uniform).
        SPEC-LIFECYCLE-001 F5. Cost class: host-side, once per run.
        """
        names, report = None, {}
        if parent_path is not None:
            names, report = _parent_overlap(model, parent_path, anchor.require_all)
        fisher = None
        if anchor.importance == "fisher":
            if parent_path is None:
                raise ConfigurationError(
                    f"training.fine_tune.anchor.importance='fisher' needs model.checkpoint_path "
                    f"to read the {FISHER_OP!r} operation from; none is declared"
                )
            fisher = read_op_state(parent_path, FISHER_OP, loaded_part=ANCHOR_PART)["diag"]
        penalty = create_loss("anchored_l2", importance=anchor.importance, weight=anchor.weight)
        penalty.bind(model, fisher, names)
        provenance = {
            "importance": anchor.importance,
            "weight": anchor.weight,
            "parent": None if parent_path is None else str(parent_path),
            "require_all": anchor.require_all,
            "n_anchored": len(penalty.anchor),
            "n_missing": len(report.get("missing", ())),
            "n_shape_mismatch": len(report.get("shape_mismatch", ())),
            **{k: v[:NAME_CAP] for k, v in report.items()},
        }
        logger.info(
            "[anchor] %d anchored, %d missing from the parent, %d shape-mismatched (excluded)",
            provenance["n_anchored"], provenance["n_missing"], provenance["n_shape_mismatch"],
        )
        return cls(penalty, model, provenance)

    @classmethod
    def for_strategy(cls, strategy: Any) -> "ParameterPenaltyHook | None":
        """The hook for ``config.training.fine_tune.anchor``, or ``None`` when none is declared."""
        fine_tune = getattr(getattr(strategy.config, "training", None), "fine_tune", None)
        anchor = fine_tune.anchor if isinstance(fine_tune, FineTuneSchema) else None
        if anchor is None:
            return None
        owner = next(k for k in type(strategy).__mro__ if "train_step" in k.__dict__)
        if not owner.__dict__.get("applies_parameter_penalty"):
            raise ConfigurationError(
                f"{type(strategy).__name__} builds its own generator closure through "
                f"{owner.__name__}.train_step, which never applies training.fine_tune.anchor; "
                "remove the anchor: training would run without the penalty."
            )
        parent = getattr(strategy.config.model, "checkpoint_path", None)
        if not parent:
            raise ConfigurationError(
                "training.fine_tune.anchor needs model.checkpoint_path: the anchor is the "
                "parent checkpoint's weights, and none is declared"
            )
        return cls.from_config(unwrap_model(strategy.generator_model), anchor, parent_path=parent)

    def apply(self, loss_total: torch.Tensor) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return ``loss_total + penalty`` and ``{"anchored_l2": penalty.detach()}``.

        SPEC-LIFECYCLE-001 F5. Cost class: per step on device, no host sync.
        """
        penalty = self.penalty(model=self.model)
        return loss_total + penalty, {LOG_KEY: penalty.detach()}
