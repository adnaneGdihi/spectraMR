"""M4Raw repetition-group discovery (data SSOT).

Grouping ``.h5`` acquisition files by subject+contrast (stripping the trailing
repetition number from the stem) is a file→dataset concern, so per the
data-loading SSOT (CLAUDE.md pitfall #11 / #13) it lives under
``src/spectramr/data/`` — *not* in ``scripts/sim2rank``. The sim2rank engine and the
``spectramr meta-evaluate`` CLI both import :func:`discover_repetition_groups` from
here, so neither has to reach across the layer boundary (``src/`` importing from
``scripts/`` is a merge-blocking violation).

Files whose stems share everything but the last two characters (the repetition
index, e.g. ``01``, ``02``) form one multi-repetition group; the bucketing is
:func:`m4raw_identity.group_by_repetition`, shared with ``M4RawRepetitionDataset``.
"""

from __future__ import annotations

import logging
from pathlib import Path

from spectramr.data.index.m4raw_identity import group_by_repetition

logger = logging.getLogger(__name__)

__all__ = ["discover_repetition_groups"]


def discover_repetition_groups(
    data_dir: Path,
    max_subjects: int | None = None,
    max_contrasts: int | None = None,
    *,
    allow_singletons: bool = False,
) -> list[list[Path]]:
    """Discover repetition groups from an m4raw directory.

    Groups files by ``repetition_group_key`` (the identity owner: the stem minus
    its 2-digit repetition number). Only groups with two or more files are kept;
    single-file groups are dropped and counted in the log.

    Args:
        data_dir: directory holding the ``.h5`` acquisitions (searched
            non-recursively first, then recursively).
        max_subjects: with ``max_contrasts``, caps the result at
            ``max_subjects * max_contrasts`` groups in sorted-filename order.
            Both or neither must be given; ``None``/``None`` keeps every group.
        max_contrasts: see ``max_subjects``.
        allow_singletons: when no multi-file group exists, return one group per
            file instead of raising. A single file is a noisy acquisition with no
            averaging, so callers must opt in explicitly.

    Returns:
        A list of repetition groups, each a sorted list of file paths.

    Raises:
        FileNotFoundError: when no ``.h5`` files are found under ``data_dir``.
        ValueError: when no multi-file group exists and ``allow_singletons`` is
            False, or when only one of the two caps is given.
    """
    if (max_subjects is None) != (max_contrasts is None):
        raise ValueError("give both max_subjects and max_contrasts, or neither")

    h5_files = sorted(data_dir.glob("*.h5"))
    if not h5_files:
        h5_files = sorted(data_dir.rglob("*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No H5 files found in {data_dir}")

    groups = group_by_repetition(h5_files)
    multi_rep_groups = [g for g in groups if len(g) >= 2]
    n_singleton = len(groups) - len(multi_rep_groups)
    if not multi_rep_groups:
        if not allow_singletons:
            raise ValueError(
                f"no multi-repetition groups under {data_dir} "
                f"({len(h5_files)} file(s)); pass allow_singletons=True to use single files"
            )
        logger.warning("No multi-repetition groups found under %s. Using single files.", data_dir)
        multi_rep_groups = [[f] for f in h5_files]
    elif n_singleton:
        logger.info("Dropped %d single-file group(s) under %s", n_singleton, data_dir)

    available = len(multi_rep_groups)
    if max_subjects is None:
        logger.info("Kept all %d repetition group(s) under %s (no cap)", available, data_dir)
        return multi_rep_groups

    cap = max_subjects * max_contrasts
    logger.info(
        "Kept %d of %d repetition group(s) under %s: first %d in sorted-filename order "
        "(max_subjects=%d x max_contrasts=%d)",
        min(cap, available),
        available,
        data_dir,
        cap,
        max_subjects,
        max_contrasts,
    )
    return multi_rep_groups[:cap]
