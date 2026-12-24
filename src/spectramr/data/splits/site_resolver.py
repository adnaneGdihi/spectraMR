"""The one site resolver: which site a record was acquired at (SPEC-LIFECYCLE-001 D12).

Every site consumer calls :func:`record_site`: the leave-one-site-out partition
(the crate's site leave-one-out, through ``ManifestLoader`` and the ``split_leakage`` replay), the ``data.groups`` site axis (:func:`site_group_label`) and the H5
``test_sites`` hold-out in ``site_split_apply``. A record's site is its ``metadata.site`` (manifest v1's ``site`` column), else the
explicit ``data.split.site_file_name_pattern``. ``systemVendor`` is never a site (user
decision, 2026-11-28); a consumer that needs a site raises on a record without one.

Cost: host-side, once per record at loader build, never per step.
"""

import logging
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, TypedDict

from spectramr.config.schemas.data.split_domain import compile_site_file_name_pattern
from spectramr.data.splits.split_utils import normalise_identities

__all__ = [
    "SITE_RESOLVER",
    "SITE_SOURCE",
    "SiteResolutionStamp",
    "SiteSplitError",
    "missing_site_message",
    "record_name",
    "record_site",
    "require_sites",
    "site_group_label",
    "site_resolution_provenance",
]

logger = logging.getLogger(__name__)

#: Names the resolver in every stamp, so a reader can refuse a file another resolver wrote.
SITE_RESOLVER = "site_resolver.record_site/v1"

#: The record key a site is read from. ``systemVendor`` is deliberately not a source.
SITE_SOURCE = "metadata.site"

_LOGGED_NAMES = 20  # fallback records named in the log before it only counts


class SiteSplitError(ValueError):
    """A record with no site under a site consumer, or a site declaration it cannot honour."""


class SiteResolutionStamp(TypedDict):
    """``split_provenance["site_resolution"]``: how the run's record sites were read."""

    resolver: str
    source: str
    file_name_pattern: str | None
    num_records: int
    num_records_from_file_name: int


@lru_cache(maxsize=8)
def _pattern(pattern: str) -> Any:
    return compile_site_file_name_pattern(pattern)


def record_name(record: Mapping[str, Any]) -> str:
    """How errors name a record: ``primary_path``, else ``file_id``."""
    for key in ("primary_path", "file_id"):
        if record.get(key) is not None:
            return str(record[key])
    return "<record with no primary_path or file_id>"


def _file_name(record: Mapping[str, Any]) -> str | None:
    if record.get("file_id"):
        return str(record["file_id"])
    if record.get("primary_path"):
        return Path(str(record["primary_path"])).stem
    return None


def _metadata_site(record: Mapping[str, Any]) -> str | None:
    meta = record.get("metadata")
    site = meta.get("site") if isinstance(meta, Mapping) else None
    text = "" if site is None else str(site).strip()
    return text.casefold() or None


def _file_name_site(record: Mapping[str, Any], pattern: str) -> str | None:
    name = _file_name(record)
    match = _pattern(pattern).fullmatch(name) if name else None
    site = (match.group("site") or "").strip() if match else ""
    return site.casefold() or None


def record_site(record: Mapping[str, Any], *, file_name_pattern: str | None = None) -> str | None:
    """The site ``record`` was acquired at, case-folded, or ``None`` when it names none.

    SPEC-LIFECYCLE-001 D12/H5. Reads ``metadata.site``; only when that is absent or blank, and
    only when ``file_name_pattern`` (``data.split.site_file_name_pattern``) is given, the
    pattern's ``site`` group full-matched against ``file_id`` (else the ``primary_path`` stem).
    It never reads ``systemVendor``, top-level or nested: a vendor is not a site.

    Cost: host-side, once per record at loader build; a dict lookup and at most one regex.
    """
    site = _metadata_site(record)
    if site is None and file_name_pattern is not None:
        site = _file_name_site(record, file_name_pattern)
    return site


def missing_site_message(record: Mapping[str, Any], consumer: str, pattern: str | None) -> str:
    """Why ``record`` has no site, naming the record, the consumer and the two sources."""
    rule = "data.split.site_file_name_pattern is not set"
    if pattern is not None:
        rule = f"site_file_name_pattern {pattern!r} does not full-match {_file_name(record)!r}"
    return (
        f"record {record_name(record)!r} has no site, which {consumer} needs: it has no "
        f"{SITE_SOURCE} and {rule}. systemVendor is not a site and is no longer read as one; "
        "set metadata.site in the manifest or declare data.split.site_file_name_pattern."
    )


def require_sites(
    records: Sequence[Mapping[str, Any]], *, file_name_pattern: str | None, consumer: str
) -> list[str]:
    """:func:`record_site` of every record, in order.

    Raises:
        SiteSplitError: A record resolves to no site (named, with ``consumer``).

    Cost: host-side, once per run at loader build; O(records).
    """
    sites: list[str] = []
    for record in records:
        site = record_site(record, file_name_pattern=file_name_pattern)
        if site is None:
            raise SiteSplitError(missing_site_message(record, consumer, file_name_pattern))
        sites.append(site)
    return sites


def site_column(
    records: Sequence[Mapping[str, Any]], *, file_name_pattern: str | None, consumer: str
) -> list[str]:
    """:func:`require_sites` in the form the crate's ``site`` column takes (casefolded)."""
    sites = require_sites(records, file_name_pattern=file_name_pattern, consumer=consumer)
    return normalise_identities(sites)


def site_group_label(
    record: Mapping[str, Any], constant: Any, file_name_pattern: str | None
) -> str:
    """The ``data.groups`` site label: :func:`record_site`, else ``constant`` case-folded.

    Raises:
        ValueError: Neither names a site (the caller wraps it in its own error type).
    """
    site = record_site(record, file_name_pattern=file_name_pattern)
    site = site or str(constant or "").strip().casefold()
    if not site:
        why = missing_site_message(record, "the data.groups site axis", file_name_pattern)
        raise ValueError(f"{why} data.groups.constants gives no 'site' either.")
    return site


def site_resolution_provenance(
    split: Any, groups: Any, records: Sequence[Mapping[str, Any]]
) -> SiteResolutionStamp | None:
    """The run's :class:`SiteResolutionStamp`, or ``None`` when nothing in the config reads a site.

    ``split`` is ``data.split``, ``groups`` is ``data.groups``. A site is read under
    ``holdout_site`` (``train_sites`` is read only beside it), ``test_sites`` or a ``site`` group
    axis. The one place that logs which records took their site from
    ``data.split.site_file_name_pattern``.

    Cost: host-side, once per run at loader build; O(records).
    """
    reads_site = split.holdout_site or split.test_sites or "site" in groups.required_axes
    if not reads_site:
        return None
    pattern = split.site_file_name_pattern
    unnamed = [] if pattern is None else [r for r in records if _metadata_site(r) is None]
    from_name = [record_name(r) for r in unnamed if _file_name_site(r, pattern)]
    if from_name:
        more = "" if len(from_name) <= _LOGGED_NAMES else f" (+{len(from_name) - _LOGGED_NAMES})"
        logger.info(
            f"[SITE] {len(from_name)} of {len(records)} records took their site from the file "
            f"name (data.split.site_file_name_pattern={pattern!r}): "
            f"{from_name[:_LOGGED_NAMES]}{more}"
        )
    return SiteResolutionStamp(
        resolver=SITE_RESOLVER,
        source=SITE_SOURCE,
        file_name_pattern=pattern,
        num_records=len(records),
        num_records_from_file_name=len(from_name),
    )
