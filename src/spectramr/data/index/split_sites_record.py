"""``split_sites.json``: which sites each split of a run saw (SPEC-LIFECYCLE-001 H5).

Written into the run directory beside ``test_split.json``
(``test_split_record.TEST_SPLIT_RECORD``), from ``pipelines/training/pipeline/outputs.py`` at
the same place and under the same main-rank gate as that record. H5's ``HPOTestSiteLeak``
reads it after each trial and raises when a test site appears in train or validation.

Unlike the provenance stamps beside it, the write is hard: a run whose sites cannot be
recorded cannot be shown not to have tuned on a test site, so a failure raises.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spectramr.data.splits.site_split import SiteSplitError, SplitSitesStamp
from spectramr.data.splits.split_provenance import SplitProvenance

__all__ = [
    "SPLIT_SITES_RECORD",
    "read_split_sites",
    "write_declared_split_sites",
    "write_split_sites",
]

SPLIT_SITES_RECORD = "split_sites.json"


def write_split_sites(run_dir: Path, stamp: SplitSitesStamp) -> Path:
    """Write ``stamp`` to ``run_dir / split_sites.json`` and return that path.

    SPEC-LIFECYCLE-001 H5. JSON with sorted keys. Rank gating stays with the caller, as for
    ``write_or_verify_test_split``; this function writes unconditionally.

    Raises:
        OSError: The file cannot be written; never swallowed.
        SiteSplitError: ``stamp`` is not a :class:`SplitSitesStamp` (a key missing or extra).

    Cost: host-side, once per run.
    """
    keys = set(stamp) if isinstance(stamp, Mapping) else set()
    if keys != SplitSitesStamp.__required_keys__:
        missing = sorted(SplitSitesStamp.__required_keys__ - keys)
        extra = sorted(keys - SplitSitesStamp.__required_keys__)
        raise SiteSplitError(
            f"{SPLIT_SITES_RECORD}: the stamp is not a SplitSitesStamp (missing {missing}, "
            f"extra {extra})."
        )
    path = Path(run_dir) / SPLIT_SITES_RECORD
    path.write_text(json.dumps(stamp, indent=2, sort_keys=True) + "\n")
    return path


def read_split_sites(run_dir: Path) -> SplitSitesStamp:
    """The stamp ``write_split_sites`` wrote into ``run_dir``.

    Raises:
        SiteSplitError: The file is missing or its keys are not those of a
            :class:`SplitSitesStamp`; a run that cannot be shown clean is not clean.

    Cost: host-side, once per run.
    """
    path = Path(run_dir) / SPLIT_SITES_RECORD
    if not path.is_file():
        raise SiteSplitError(f"{path} is missing: the run recorded no sites.")
    stamp = json.loads(path.read_text())
    if not isinstance(stamp, dict) or set(stamp) != SplitSitesStamp.__required_keys__:
        raise SiteSplitError(f"{path} is not a SplitSitesStamp (keys {sorted(stamp)}).")
    return stamp  # type: ignore[return-value]


def write_declared_split_sites(
    run_dir: Path, test_sites: Any, data_split: SplitProvenance | None
) -> Path | None:
    """Write ``data_split.sites`` when ``data.split.test_sites`` is declared; else ``None``.

    ``data_split`` is the director's ``split_provenance`` (``TrainingEnvironment.data_split``).

    Raises:
        SiteSplitError: ``test_sites`` is declared and the build recorded no ``sites`` stamp.

    Cost: host-side, once per run.
    """
    if not test_sites:
        return None
    stamp = data_split.sites if data_split is not None else None
    if stamp is None:
        raise SiteSplitError(
            f"data.split.test_sites is declared but the data build recorded no sites, so "
            f"{SPLIT_SITES_RECORD} cannot show the test sites were kept out of training."
        )
    return write_split_sites(run_dir, stamp)
