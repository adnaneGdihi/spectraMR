"""``data.split.test_sites`` and ``data.split.few_shot`` at the load sites (SPEC-LIFECYCLE-001 H5, F8).

The director calls :func:`site_split_config` once per build. ``ManifestLoader.load_index`` passes
:func:`side_select`'s ``select`` (the few-shot draw on train, the ``max_*_subjects`` caps) with the
split call of a pool, then stamps with :func:`finish_sides`; a route whose sides are two manifests
calls :func:`partition_pre_split`. Every partition step is a ``spectramr_io`` call with a strategy
from ``strategy_table``. The stamps describe the sides the run serves.

Cost: host-side, once per run at loader build, never per step.
"""

from dataclasses import dataclass, field
from typing import Any

from spectramr.config.schemas.enums import SplitRole
from spectramr.data.splits.declared_subjects import RELEASE
from spectramr.data.splits.few_shot import (
    FewShotStamp,
    SeedOrigin,
    few_shot_seed,
    require_few_shot_route,
)
from spectramr.data.splits.resolve import (
    normalise_identity,
    split_by_strategy,
    split_indices,
    subject_column,
)
from spectramr.data.splits.site_resolver import site_column
from spectramr.data.splits.site_split import (
    SiteSplitError,
    SplitSitesStamp,
    normalise_sites,
    split_sites_stamp,
    validate_test_sites,
)
from spectramr.data.splits.split_guard import records_digest
from spectramr.data.splits.split_utils import FILE_KEYS
from spectramr.data.splits.strategy_table import (
    crate_select,
    hold_test_sites,
    pre_split_indices,
)

__all__ = [
    "SideSelect",
    "SiteSplitSink",
    "finish_sides",
    "partition_pre_split",
    "pool_columns",
    "side_select",
    "site_split_config",
]

Records = list[dict[str, Any]]


@dataclass
class SiteSplitSink:
    """Where a load site records what it did: its two stamps and the dropped records.

    ``sites`` and ``few_shot`` are the director's ``SplitProvenance`` fields of the same
    names; ``test_records`` collects the records at a test site, for the split guard.
    ``derived_few_shot_seed`` is the one input: the director's
    ``SeedPlan.split_seed("few_shot", dataset_type)``, drawn with when ``few_shot.seed`` is unset.
    """

    derived_few_shot_seed: int | None = None
    sites: SplitSitesStamp | None = None
    few_shot: FewShotStamp | None = None
    test_records: Records = field(default_factory=list)


def site_split_config(
    data_config: Any, role: SplitRole | str, *, pre_split: bool, paired_route: bool
) -> Any:
    """The ``data`` config a build loads with, once its ``test_sites``/``few_shot`` are admissible.

    An ``EVALUATION`` build (test pass, calibration, infer copy) serves its manifest whole, so
    it gets a copy without both knobs: they shape training only. A ``TRAINING`` build gets
    ``data_config`` back unchanged. ``pre_split`` says whether ``ManifestLoader`` builds this
    route's split (self-indexed types, ``manifest_roles`` and image folders do not).

    Raises:
        SiteSplitError: see ``site_split.validate_test_sites``, or the route builds no pre-split.
        FewShotError: ``few_shot`` on a self-indexed type.

    Cost: host-side, once per build.
    """
    split, dataset_type = data_config.split, data_config.dataset_type
    if split.test_sites is None and split.few_shot is None:
        return data_config
    if SplitRole(role) is SplitRole.EVALUATION:
        bare = split.model_copy(update={"test_sites": None, "few_shot": None})
        return data_config.model_copy(update={"split": bare})
    validate_test_sites(
        split.test_sites,
        holdout_site=split.holdout_site,
        train_sites=split.train_sites,
        dataset_type=dataset_type,
        paired_route=paired_route,
    )
    if split.few_shot is not None:
        require_few_shot_route(dataset_type)
    if not pre_split and (split.test_sites or split.few_shot is not None):
        raise SiteSplitError(
            f"data.split.test_sites / few_shot are applied by ManifestLoader, and "
            f"dataset_type={dataset_type!r} on this route (manifest_roles or an image folder) "
            "does not load through it."
        )
    return data_config


@dataclass(frozen=True)
class SideSelect:
    """The crate ``select`` a load site passes with its split call, and the few-shot seed in it."""

    select: dict[str, Any] | None
    few_shot_seed: int | None = None
    seed_origin: SeedOrigin | None = None


def side_select(split: Any, sink: SiteSplitSink | None) -> SideSelect:
    """The ``max_{train,val}_subjects`` caps and the few-shot draw of ``split``, as one ``select``.

    The few-shot seed is ``few_shot.seed``, else the sink's SeedPlan seed.

    Raises:
        FewShotError: the draw has no seed.
    """
    few = split.few_shot
    if few is None:
        return SideSelect(crate_select(split, None))
    derived = None if sink is None else sink.derived_few_shot_seed
    seed, origin = few_shot_seed(few.seed, derived)
    return SideSelect(crate_select(split, seed), seed, origin)


def finish_sides(
    split: Any,
    train: Records,
    val: Records,
    dropped: Records,
    sink: SiteSplitSink | None,
    *,
    drawn: SideSelect,
    table: Records,
    selected: list[str],
) -> None:
    """Stamp the sides one split call served: the sites stamp, the held-out test records, and the
    few-shot stamp (``table`` is the record table that call drew from)."""
    if sink is None:
        return
    if split.test_sites:
        sink.sites = split_sites_stamp(
            train,
            val,
            dropped,
            declared_test_sites=sorted(normalise_sites(split.test_sites)),
            holdout_site=split.holdout_site,
            file_name_pattern=split.site_file_name_pattern,
        )
        sink.test_records.extend(dropped)
    if drawn.few_shot_seed is not None:
        sink.few_shot = FewShotStamp(
            num_subjects=split.few_shot.num_subjects,
            seed=drawn.few_shot_seed,
            seed_origin=drawn.seed_origin,
            pool_sha256=records_digest(table),
            selected=list(selected),
        )


def pool_columns(
    pool: Records, split: Any, strategy: dict[str, Any], subjects: list[str], naming: str
) -> dict[str, list]:
    """The crate's string columns for one pool under ``strategy``: ``subjects``, the site or
    the normalised ``split_hint`` when the strategy reads one, and the file name when ``naming``
    is not the release rule (the crate cross-checks it against ``subjects``)."""
    columns: dict[str, list] = {"subject_id": subjects}
    if naming != RELEASE:
        columns["relative_path"] = [str(next(r[k] for k in FILE_KEYS if r.get(k))) for r in pool]
    if strategy.get("axis") == "site":
        consumer = "data.split.holdout_site" if split.holdout_site else "data.split.test_sites"
        columns["site"] = site_column(
            pool, file_name_pattern=split.site_file_name_pattern, consumer=consumer
        )
    if strategy.get("by") == "hints":
        columns["split_hint"] = [
            None if r.get("split_hint") is None else normalise_identity(r["split_hint"])
            for r in pool
        ]
    return columns


def partition_pre_split(
    split: Any,
    train: Records,
    val: Records,
    sink: SiteSplitSink | None,
    *,
    seed: int,
    source: str = "the pre-split sides",
) -> tuple[Records, Records]:
    """Sides a route already decided: hold the test sites out, then cap and draw few-shot.

    The holdout is one crate call and the caps and draw a second over both sides
    (``pre_split`` by index); the crate cannot run a site holdout on a pre-split in one call.
    ``source`` names the manifests in a refusal of a record without a ``subject_id``.
    """
    dropped: Records = []
    if split.test_sites:
        pool = [*train, *val]
        columns = {
            "subject_id": subject_column(pool, source),
            "site": site_column(
                pool,
                file_name_pattern=split.site_file_name_pattern,
                consumer="data.split.test_sites",
            ),
        }
        kept, held, _, _ = split_indices(columns, hold_test_sites(split), seed, naming=RELEASE)
        n = len(train)
        train = [pool[i] for i in kept if i < n]
        val = [pool[i] for i in kept if i >= n]
        dropped = [pool[i] for i in held]
    pool = [*train, *val]
    drawn = side_select(split, sink)
    chosen: list[str] = []
    if drawn.select is not None:
        subjects = subject_column(pool, source)
        train, val, chosen = _select_on_side_namespaced_ids(pool, len(train), subjects, drawn, seed)
    finish_sides(split, train, val, dropped, sink, drawn=drawn, table=pool, selected=chosen)
    return train, val


def _select_on_side_namespaced_ids(
    pool: Records, n_train: int, subjects: list[str], drawn: SideSelect, seed: int
) -> tuple[Records, Records, list[str]]:
    """Cap and draw few-shot on sides another route decided: ``pool[:n_train]`` is train.

    Identities are namespaced by side (``train:``/``val:``), so a subject on both sides is capped
    per side and its overlap is left to the split guard and the leakage audit: ``pre_split`` by
    indices would refuse it. Crate follow-up: an opt-out of that disjointness check, or the test
    site holdout and the select in one call, retires this namespacing.
    """
    on_val = pre_split_indices(list(range(n_train, len(pool))))
    # Workaround until the crate follow-up lands; do not widen it to another route.
    sides = ["train" if i < n_train else "val" for i in range(len(pool))]
    columns = {"subject_id": [f"{side}:{x}" for side, x in zip(sides, subjects, strict=True)]}
    train, val, _, chosen = split_by_strategy(
        pool, columns, on_val, seed, drawn.select, naming=RELEASE
    )
    return train, val, [c.removeprefix("train:") for c in chosen]
