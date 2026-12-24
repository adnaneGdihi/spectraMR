"""Dataset-type, acquisition-axes and split-strategy rules of DataConfigSchema."""

from typing import TYPE_CHECKING

from spectramr.config.schemas.data.constants import CANONICAL_DATASET_TYPES, DATASET_TYPE_ALIASES
from spectramr.config.schemas.enums import GroupAxis

if TYPE_CHECKING:
    from spectramr.config.schemas.data import DataConfigSchema


def normalise_acquisition_axes(value: list[str] | None) -> list[str] | None:
    """Reject an axis name the Axis enum does not define.

    A typo must raise here, not resolve to an empty set downstream: the
    whole point of the declaration is to make a regime's required axis
    checkable, and a silently-dropped ``"echoes"`` would turn a positive
    claim into "this arm carries nothing" -- rejecting the very arm it was
    written to admit (pitfall #9). Normalised to lower case so ``ECHO`` and
    ``echo`` are the same declaration.
    """
    if value is None:
        return None
    from spectramr.config.schemas.enums import Axis

    valid = {a.value for a in Axis}
    out: list[str] = []
    for raw in value:
        name = str(raw).strip().lower()
        if name not in valid:
            raise ValueError(
                f"data.acquisition_axes: {raw!r} is not an Axis. Valid axes: {sorted(valid)}."
            )
        out.append(name)
    # Deterministic and duplicate-free, so two spellings of the same
    # declaration compare equal in provenance.
    return sorted(set(out))


def fold_dataset_type(value: str) -> str:
    """Lower-case ``value``, fold a legacy alias, and require a known or registered type."""
    value = value.lower()

    # Single source of truth: CANONICAL_DATASET_TYPES / DATASET_TYPE_ALIASES at module scope.
    valid = list(CANONICAL_DATASET_TYPES)
    aliases = DATASET_TYPE_ALIASES

    # Map alias to canonical type
    if value in aliases:
        value = aliases[value]

    # Plugin names come from DATASET_REGISTRY via the core port, so this Tier-0 check never imports data/.
    if value not in valid:
        from spectramr.core.dataset_type_names import registered_dataset_types
        from spectramr.plugins import discover_plugins

        discover_plugins("spectramr.datasets")
        out_of_tree = registered_dataset_types() - set(CANONICAL_DATASET_TYPES)
        if value not in out_of_tree:
            raise ValueError(
                f"dataset_type={value!r} is not recognised. Canonical types: "
                f"{list(CANONICAL_DATASET_TYPES)}. Registered out-of-tree: "
                f"{sorted(out_of_tree)}. Accepted aliases (folded to a canonical type "
                f"before dispatch): {sorted(DATASET_TYPE_ALIASES)}."
            )
    return value


def check_split_strategy(data: "DataConfigSchema") -> None:
    """Validate split_strategy against required companion fields.

    - ``loso`` requires ``holdout_site`` to be set.
    - ``manifest`` requires ``index_path`` to be set.
    - ``directory`` warns if data_root has no ``train/`` subdir.

    Returns:
        Validated config instance.

    Raises:
        ValueError: If required companion fields are missing.
    """
    strategy = data.split.type
    pool_test = strategy in ("manifest", "random") and bool(data.source.index_path)
    if data.enable_test_split and not (
        data.source.test_index_path or data.source.paired_manifest_path or pool_test
    ):
        raise ValueError(
            "data.enable_test_split: true declares a held-out test split, but there is no "
            "route for it: set data.source.test_index_path, a paired_manifest_path whose "
            "partition the config owns (split.type 'random' or 'loso_subject'), "
            "split.type 'manifest' on an index_path whose split_hint carries a test side, or "
            "split.type 'random' on an index_path to carve a seeded test_split fraction."
        )
    val_ids = set(data.split.val_subjects or [])
    test_ids = set(data.split.test_subjects or [])
    if strategy == "subjects" and not (val_ids or test_ids):
        raise ValueError(
            "split.type='subjects' requires split.val_subjects and/or split.test_subjects; "
            "with neither, every subject would land in training."
        )
    if val_ids & test_ids:
        raise ValueError(
            f"split.val_subjects and split.test_subjects overlap on {sorted(val_ids & test_ids)}: "
            "a subject in both splits leaks the held-out test set into validation."
        )
    if val_ids and strategy != "subjects":
        raise ValueError("split.val_subjects is only read under split.type='subjects'.")
    if test_ids and strategy not in ("subjects", "loso_subject"):
        raise ValueError(
            "split.test_subjects is only read under split.type='subjects' or 'loso_subject'."
        )
    strategy = data.split.type
    if strategy == "loso_subject" and (data.split.holdout_subject is None) == (
        data.split.loso_fold is None
    ):
        raise ValueError(
            "split.type='loso_subject' requires EXACTLY ONE of "
            "'split.holdout_subject' (an explicit id) or 'split.loso_fold' (an index "
            "into the sorted subject list). Both would disagree; neither "
            "leaves the held-out subject undefined, and the run would "
            "silently validate on training subjects."
        )
    _check_site_knobs(data)
    _refuse_partial_whole_pool(data)
    if strategy == "loso":
        if not data.split.holdout_site:
            raise ValueError(
                "split.type='loso' requires 'split.holdout_site' to be set. "
                "Specify the site name to hold out for validation."
            )
    elif (
        strategy == "manifest"
        and not data.source.index_path
        and not data.source.paired_manifest_path
    ):
        raise ValueError(
            "split.type='manifest' requires either 'source.index_path' "
            "or 'source.paired_manifest_path' to be set. Provide a path to "
            "the training manifest (pkl/json) or a v4 paired manifest."
        )
    return


def _refuse_partial_whole_pool(data: "DataConfigSchema") -> None:
    """Refuse ``validation_fraction: 1`` beside a split that names its own validation part."""
    split = data.split
    if not split.scores_every_record:
        return
    companions = {
        "holdout_site": split.holdout_site,
        "test_sites": split.test_sites,
        "holdout_subject": split.holdout_subject,
        "loso_fold": split.loso_fold,
        "val_subjects": split.val_subjects,
        "test_subjects": split.test_subjects,
        "train_sites": split.train_sites,
        "few_shot": split.few_shot,
    }
    named = [name for name, value in companions.items() if value is not None]
    if split.type not in ("random", "auto") or named:
        raise ValueError(
            "data.split.validation_fraction: 1 scores every record, but data.split also declares "
            f"type={split.type!r}{f' with {named}' if named else ''}. Use type random or auto "
            "alone, or a fraction below 1."
        )


def _check_site_knobs(data: "DataConfigSchema") -> None:
    """Refuse a site knob nothing reads: each must have a consumer on the arm's route."""
    split = data.split
    # train_sites is read only beside holdout_site, so it alone does not read a site.
    if split.site_file_name_pattern and not (
        split.holdout_site or split.test_sites or GroupAxis.SITE in data.groups.required_axes
    ):
        raise ValueError(
            "data.split.site_file_name_pattern is read only by a site consumer "
            "(split.holdout_site, split.test_sites, or 'site' in data.groups.required_axes); "
            "none is set, so the pattern would be inert."
        )
    if split.train_sites and not split.holdout_site:
        raise ValueError(
            "data.split.train_sites is read only beside split.holdout_site (it restricts the "
            "training sites of a leave-one-site-out split); without one it would be inert."
        )
    if data.multi_domain.enabled and (split.test_sites or split.few_shot is not None):
        raise ValueError(
            "data.split.test_sites / few_shot are not applied under data.multi_domain: each "
            "domain builds its own split. Declare them on a single-domain arm."
        )
