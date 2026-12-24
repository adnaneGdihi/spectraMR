"""Test-site invisibility for HPO (SPEC-LIFECYCLE-001 H5).

A study may not tune on a held-out site: the base arm must not score a test index, no search path
may move the split or the source, and each finished trial's ``split_sites.json`` must show no test
site in its train or validation split. Host-side, once per study (refusal) and once per trial (leak).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from spectramr.application.hpo.study import ResolvedStudy
from spectramr.application.hpo.validation import HPOSearchSpaceError
from spectramr.data.index.split_sites_record import read_split_sites
from spectramr.data.splits.site_split import SiteSplitError, normalise_sites, validate_test_sites

__all__ = [
    "HPOTestSiteLeak",
    "check_trial_split_sites",
    "declared_test_sites",
    "refuse_test_site_exposure",
]


class HPOTestSiteLeak(RuntimeError):  # noqa: N818 - name fixed by SPEC-LIFECYCLE-001 H5
    """A trial's train or validation split contained a declared test site."""


def _dig(tree: dict[str, Any], dotted: str) -> Any:
    node: Any = tree
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def declared_test_sites(base: dict[str, Any]) -> list[str]:
    """The case-folded ``data.split.test_sites`` of a raw base arm (empty when undeclared)."""
    return sorted(normalise_sites(_dig(base, "data.split.test_sites")))


def refuse_test_site_exposure(study: ResolvedStudy) -> None:
    """Refuse a study whose trials could see a test site (SPEC-LIFECYCLE-001 H5)."""
    base = study.base_dict
    for key in ("test_index_path", "test_pass"):
        if _dig(base, f"data.source.{key}") is not None:
            raise HPOSearchSpaceError(
                f"the base arm sets data.source.{key}: a trial would score the held-out test set. "
                f"Remove it; the test set is scored once, on the exported best arm."
            )
    for path in study.space:
        if path.startswith(("data.split.", "data.source.")):
            raise HPOSearchSpaceError(
                f"search path {path!r} lies under data.split/data.source: a trial could move the "
                "split or the data it tunes on. Fix it in the base arm instead."
            )
    tests = declared_test_sites(base)
    try:
        validate_test_sites(
            tests,
            holdout_site=_dig(base, "data.split.holdout_site"),
            train_sites=_dig(base, "data.split.train_sites"),
            dataset_type=study.settings.data.dataset_type,
            paired_route=False,
        )
    except SiteSplitError as exc:
        raise HPOSearchSpaceError(str(exc)) from exc
    if _dig(base, "data.split.type") == "loso" and not tests:
        raise HPOSearchSpaceError(
            "data.split.type is `loso` but data.split.test_sites is absent: the left-out site is "
            "the validation set, so the study has no site that is kept from the tuner. Declare test_sites."
        )


def check_trial_split_sites(trial_dir: Path, test_sites: Sequence[str]) -> None:
    """Raise ``HPOTestSiteLeak`` when a trial saw a test site, or cannot be shown not to have."""
    try:
        stamp = read_split_sites(trial_dir)
    except SiteSplitError as exc:
        raise HPOTestSiteLeak(f"{exc} A trial that cannot be shown clean of test sites is not clean.") from exc
    tests = normalise_sites(list(test_sites))
    for split in ("train", "val"):
        seen = sorted(tests & normalise_sites(stamp[split]))
        if seen:
            raise HPOTestSiteLeak(f"{trial_dir}: the {split} split saw test site(s) {seen}.")
