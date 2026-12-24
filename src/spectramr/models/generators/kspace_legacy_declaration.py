"""The declared values of an unmarked k-space generator checkpoint, and the one refusal for it.

Every checkpoint this build writes carries a marker for each fact that decides how its
weights are read, default or not, so an absent marker can only mean the checkpoint predates
it. Such a checkpoint loads only when ``model.model_kwargs.legacy_checkpoint_markers`` names
the fact's value; a marker the checkpoint does carry always wins over the declaration.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from torch import nn

LEGACY_MARKERS_KNOB = "legacy_checkpoint_markers"
#: A plain attribute the load hooks read, so they never touch a (possibly sharded) buffer.
LEGACY_MARKERS_ATTR = "_legacy_checkpoint_markers"


def declared_marker(module: nn.Module, fact: str) -> Any | None:
    """The value ``legacy_checkpoint_markers`` declares for ``fact``; None when not declared."""
    return (getattr(module, LEGACY_MARKERS_ATTR, None) or {}).get(fact)


def unmarked_message(
    fact: str, marker: str, values: object, undeclared: Mapping[str, object] | None = None
) -> str:
    """The refusal for a checkpoint with no marker for ``fact`` and no declaration.

    ``undeclared`` maps every fact the state dict is unmarked for and nothing declares to its
    legal values; with more than one, the refusal names them all and the mapping to paste.
    """
    message = (
        f"Checkpoint carries no {fact} marker ({marker}): it was saved before that marker "
        f"existed, so it cannot say how its weights read {fact}. If you know the value it "
        f"was trained with, declare model.model_kwargs.{LEGACY_MARKERS_KNOB}: "
        f"{{{fact}: <value>}} (one of {values}); otherwise retrain the arm."
    )
    if not undeclared or len(undeclared) < 2:
        return message
    skeleton = ", ".join(
        f"{name}: <{legal if isinstance(legal, str) else '|'.join(map(str, legal))}>"
        for name, legal in undeclared.items()
    )
    return (
        f"{message} This checkpoint is unmarked and undeclared for {len(undeclared)} facts: "
        f"{', '.join(undeclared)}. Declare them together, each with the value it was trained "
        f"with: model.model_kwargs.{LEGACY_MARKERS_KNOB}: {{{skeleton}}}."
    )
