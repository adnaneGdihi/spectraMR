"""Site declarations and the site stamp (SPEC-LIFECYCLE-001).

The site partition itself (leave-one-site-out, ``train_sites``, ``test_sites`` held out) is
``spectramr_io``, reached through ``strategy_table`` from ``site_split_apply`` and
``ManifestLoader.load_index``. :func:`validate_test_sites` checks a ``test_sites`` declaration
once per build (and for HPO before any record exists); :func:`split_sites_stamp` is what
``split_sites.json`` records.

Cost: host-side, one pass over the record lists at loader build, never per step.
"""

from collections.abc import Mapping, Sequence
from typing import Any, TypedDict

from spectramr.data.splits.site_resolver import SITE_RESOLVER, SiteSplitError, require_sites
from spectramr.data.splits.split_utils import normalise_identities

__all__ = [
    "SITE_RESOLVER",
    "SiteSplitError",
    "SplitSitesStamp",
    "normalise_sites",
    "split_sites_stamp",
    "validate_test_sites",
]


class SplitSitesStamp(TypedDict):
    """What ``split_sites.json`` records: the sites each split saw, and what was declared.

    ``train``, ``val`` and ``test`` are the sorted, de-duplicated ``record_site`` values of
    the records each split serves; ``test`` holds the sites of the records
    the crate held out. ``declared_test_sites`` and ``holdout_site`` are the
    config's values, normalised to lists. ``resolver`` is :data:`SITE_RESOLVER`.
    """

    train: list[str]
    val: list[str]
    test: list[str]
    declared_test_sites: list[str]
    holdout_site: list[str]
    resolver: str


def normalise_sites(value: str | Sequence[str] | None) -> frozenset[str]:
    """A ``holdout_site``/``train_sites`` value as a case-folded set; a string is one site."""
    if value is None:
        return frozenset()
    items = [value] if isinstance(value, str) else list(value)
    return frozenset(normalise_identities(v for v in items if str(v).strip()))


def validate_test_sites(
    test_sites: Sequence[str] | None,
    *,
    holdout_site: str | Sequence[str] | None,
    train_sites: Sequence[str] | None,
    dataset_type: str,
    paired_route: bool,
) -> frozenset[str]:
    """The declared test sites, case-folded, once the declaration is shown admissible.

    SPEC-LIFECYCLE-001 H5. ``holdout_site`` may be a string or a list; both are normalised
    the same way. Returns an empty set when ``test_sites`` is ``None``.

    Raises:
        SiteSplitError: ``dataset_type`` is self-indexed (``self_indexed_dataset_types()``:
            it builds its own split, so nothing could drop the records), the arm is on the
            paired-manifest route (it carries no site), or a test site is also a
            ``holdout_site`` or ``train_sites`` entry.

    Cost: host-side, once per run at loader build.
    """
    sites = normalise_sites(test_sites)
    if not sites:
        return sites
    from spectramr.data.builders.dataset_instantiator import self_indexed_dataset_types

    if dataset_type in self_indexed_dataset_types():
        raise SiteSplitError(
            f"data.split.test_sites is not applied on dataset_type={dataset_type!r}: it builds "
            "its own split, so no load site could drop the test-site records."
        )
    if paired_route:
        raise SiteSplitError(
            f"data.split.test_sites is not applied on the paired route ({dataset_type!r}): its "
            "records carry no site. Hold the test subjects out with data.split.test_subjects."
        )
    for field, value in (("holdout_site", holdout_site), ("train_sites", train_sites)):
        clash = sorted(sites & normalise_sites(value))
        if clash:
            raise SiteSplitError(
                f"data.split.test_sites {clash} is also in data.split.{field}: a test site "
                "cannot be validated or trained on."
            )
    return sites


def split_sites_stamp(
    train: Sequence[Mapping[str, Any]],
    val: Sequence[Mapping[str, Any]],
    test: Sequence[Mapping[str, Any]],
    *,
    declared_test_sites: Sequence[str],
    holdout_site: str | Sequence[str] | None,
    file_name_pattern: str | None = None,
) -> SplitSitesStamp:
    """The :class:`SplitSitesStamp` of one run's splits, every site through ``record_site``.

    SPEC-LIFECYCLE-001 H5. ``site_split_apply`` fills ``split_provenance["sites"]`` with it.

    Raises:
        SiteSplitError: A record resolves to no site.

    Cost: host-side, once per run at loader build; O(records).
    """

    def seen(records: Sequence[Mapping[str, Any]], split: str) -> list[str]:
        sites = require_sites(
            records, file_name_pattern=file_name_pattern, consumer=f"split_sites.json ({split})"
        )
        return sorted(set(sites))

    return SplitSitesStamp(
        train=seen(train, "train"),
        val=seen(val, "val"),
        test=seen(test, "test"),
        declared_test_sites=sorted(normalise_sites(declared_test_sites)),
        holdout_site=sorted(normalise_sites(holdout_site)),
        resolver=SITE_RESOLVER,
    )
