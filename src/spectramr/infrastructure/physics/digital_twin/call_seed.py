"""The per-call seed of a twin forward that was not given one: a draw of the ``twin_degradation`` stream."""

from __future__ import annotations

import random

from spectramr.core.seeding import require_plan


def draw_call_seed() -> int:
    """Seed for this call from the installed run plan; raises when none is installed.

    A script or a test installs a plan (or passes ``seed=``); a DataLoader worker gets the run's plan
    from ``seeding.worker_init``. The call index comes from the host ``random`` module, which the
    handler seeds per rank and per worker and the checkpoint restores, so a resumed run keeps its
    sequence. No device work.
    """
    return require_plan().stream("twin_degradation", random.getrandbits(31))
