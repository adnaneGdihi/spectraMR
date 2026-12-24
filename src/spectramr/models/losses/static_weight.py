"""The construction-time weight of one loss, read from the weight table.

``resolve_loss_weight`` answers "what does this term weigh at iteration N"; a builder
or strategy ``__init__`` that bakes a scalar in once needs the iteration-free answer.
"""

from __future__ import annotations

from spectramr.models.losses.weights import LossWeightTable, resolve_loss_weight


def static_loss_weight(table: LossWeightTable, name: str) -> float:
    """The declared weight of ``name`` with the warm-up gate open, else its schema default.

    Raises ``ConfigurationError`` for a term declared nowhere with no ``lambda_<name>`` field.
    """
    return resolve_loss_weight(table, name, iteration=table.warmup_iterations)
