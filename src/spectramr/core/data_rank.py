"""The one data-parallel rank resolver for random streams.

Ranks that share one data replica (tensor, context, spatial or pipeline peers) must draw the same
timesteps and masks, so a non-trivial mesh keys the stream by data-parallel rank. Without a mesh it
is the global rank, read from the launcher's environment so it is correct before
``init_process_group``.
"""

from __future__ import annotations

from spectramr.core.env import distributed_rank
from spectramr.core.parallel_groups import current_dp_layout


def data_rank() -> int:
    """This process's data-parallel rank, ``0`` outside a distributed launch."""
    layout = current_dp_layout()
    return layout.rank if layout is not None else (distributed_rank() or 0)
