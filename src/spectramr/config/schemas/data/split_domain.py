"""Data domain and split blocks."""

import re
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from spectramr.config.schemas.data.data_domain import DataDomainConfigSchema  # noqa: F401
from spectramr.config.schemas.data.loader import _DATA_SUBBLOCK
from spectramr.config.schemas.renames import reject_renamed_keys


def compile_site_file_name_pattern(pattern: str) -> re.Pattern[str]:
    """``pattern`` compiled, once shown to name a ``site`` group; raises ``ValueError`` otherwise.

    The one rule for ``data.split.site_file_name_pattern``: the schema validates with it and
    ``data/splits/site_split.py`` compiles with it, so the loader never sees a pattern the config
    did not accept.
    """
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise ValueError(
            f"data.split.site_file_name_pattern {pattern!r} is not a regex: {exc}"
        ) from None
    if "site" not in compiled.groupindex:
        raise ValueError(
            f"data.split.site_file_name_pattern {pattern!r} has no named group 'site': write "
            "the part of the file name that is the site as (?P<site>...)"
        )
    return compiled


class FewShotConfigSchema(BaseModel):
    """``data.split.few_shot``: train on ``num_subjects`` subjects drawn at ``seed`` (F8).

    Drawn from the train split after ``test_sites`` are dropped; nested for one seed (the
    1-subject set lies inside the 5-subject set). Applied by ``data/splits/site_split_apply.py``.
    An unset ``seed`` derives from the SeedPlan (``split_seed("few_shot", dataset_type)``).
    """

    model_config = _DATA_SUBBLOCK

    _reject_renamed = model_validator(mode="before")(
        classmethod(reject_renamed_keys("data.split.few_shot"))  # type: ignore[arg-type]
    )

    num_subjects: int = Field(ge=1, description="Subjects kept in the train split.")
    seed: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Seed of the subject draw (torch.randperm), used as given; unset derives it from "
            "run.seeds.split through the SeedPlan split_draw stream."
        ),
    )


class DataSplitConfigSchema(BaseModel):
    """How the corpus is partitioned into train and validation.

    Reads as the question a reader actually has: *what decides which records
    train and which validate?* ``type`` answers it, and the rest are that
    choice's companions -- ``loso`` needs ``holdout_site``, ``loso_subject``
    needs exactly one of ``holdout_subject`` / ``loso_fold``, ``random`` needs
    ``validation_fraction``. Grouping them puts the strategy next to the fields
    that make it valid, which is what ``validate_split_strategy`` checks.

    ``validation_split`` becomes ``validation_fraction``: it is a fraction in
    [0, 1], not a split, and ``<thing>_fraction`` is the ratified spelling
    (12 uses vs 5 ``_ratio``).

    ``test_split`` is deliberately NOT here. No code reads it -- its only
    consumer, ``scripts/evaluation/run_test_inference.py``, raises three
    attribute reads before reaching it -- so there is no held-out test set to
    configure. Giving an inert knob a tidy home implies it works; the same call
    was made for ``use_async_dataloader`` above and ``optimization.num_steps``
    in phase 8. It stays flat and visibly odd until issue #665 decides whether
    to wire or delete it.
    """

    model_config = _DATA_SUBBLOCK

    type: Literal["auto", "directory", "manifest", "random", "loso", "loso_subject", "subjects"] = (
        Field(
            default="auto",
            description=(
                "How to partition data into train/val splits. "
                "'directory': expects train/ and val/ subdirectories in data_root. "
                "'manifest': uses index_path and validation_index_path pkl/json files. "
                "'random': random split using split.validation_fraction. "
                "'loso': leave-one-SITE-out, requires holdout_site. "
                "'loso_subject': leave-one-SUBJECT-out, requires holdout_subject or "
                "loso_fold. "
                "'subjects': explicit subject ids in val_subjects / test_subjects. "
                "'auto': infers from available config (backward-compatible cascade).\n\n"
                "NOTE the two 'loso' spellings are different designs and the "
                "collision is deliberate-but-dangerous: 'loso' holds out a SITE "
                "(multi-centre generalisation) and needs a site tag the ULF cohort "
                "does not have; 'loso_subject' holds out a SUBJECT, which is what a "
                "10-subject cohort needs so no subject appears in both splits."
            ),
        )
    )

    validation_fraction: float = Field(
        default=0.1,
        ge=0,
        le=1,
        description=(
            "Fraction of records held out for validation under "
            "split.type='random' (and the 'auto' cascade when it lands there). 1 is for a "
            "parameter-free model on dataset_type='quantitative': every record is scored "
            "and no train loader is built."
        ),
    )

    # --- leave-one-out companions ---
    holdout_site: str | list[str] | None = Field(
        default=None,
        description=(
            "Site ID(s) to exclude from training and use EXCLUSIVELY for "
            "validation (Leave-One-Site-Out). Required by type='loso'."
        ),
    )
    train_sites: list[str] | None = Field(
        default=None,
        description=("Sites to include in training (if None, includes all except holdout_site)."),
    )
    site_file_name_pattern: str | None = Field(
        default=None,
        description=(
            "Fallback site rule: a regex with a named group 'site', full-matched against a "
            "record's file_id (else its file stem), used only for records with no "
            "metadata.site. None (default): a record's site is its metadata.site alone, and a "
            "site consumer (holdout_site, data.groups site axis) raises on a "
            "record without one. systemVendor is never a site. Records that took their site "
            "from this rule are logged and counted in provenance."
        ),
    )
    test_sites: list[str] | None = Field(
        default=None,
        description=(
            "Sites whose records are dropped from train and validation (exact, case-folded "
            "match on each record's site). Recorded in split_sites.json, which HPO reads to "
            "show no trial saw a test site. Refused on self-indexed and paired routes and "
            "when it overlaps holdout_site or train_sites."
        ),
    )
    few_shot: FewShotConfigSchema | None = Field(
        default=None,
        description=(
            "Seeded nested subject subset of the train split; spectramr_io refuses it beside "
            "max_train_subjects."
        ),
    )
    holdout_subject: str | None = Field(
        default=None,
        description=(
            "Subject id held out for validation under type='loso_subject'. "
            "Mutually exclusive with loso_fold."
        ),
    )
    loso_fold: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Index into the SORTED list of subject ids present in the manifest, "
            "so a cohort of N subjects is covered by folds 0..N-1 without "
            "hand-writing each subject id. Deterministic: the sort is on the id "
            "string, not on manifest order, so the same fold means the same "
            "subject across runs and machines."
        ),
    )
    val_subjects: list[str] | None = Field(
        default=None,
        description=(
            "Subject ids held out for validation under type='subjects' (paired-manifest route). "
            "Every record of a listed subject, repeat scans included, goes to validation."
        ),
    )
    test_subjects: list[str] | None = Field(
        default=None,
        description=(
            "Subject ids held out as the TEST partition on the paired-manifest route. "
            "Under type='subjects' they are the explicit list; under 'loso_subject' they are "
            "the test set beside the held-out validation subject. Test records are never "
            "unpaired."
        ),
    )

    # --- Smoke / debug subsampling ---
    # Cap the number of records materialized per split. The TorchIO
    # ``SubjectsDataset`` builder is eager (every record is loaded +
    # coil-processed up front), so the build cost scales linearly with
    # split size. For a 10-iteration smoke test that build dominates the
    # wallclock; capping the split to a handful of subjects collapses the
    # build from minutes to seconds without weakening config/wiring
    # validation. ``None`` (default) means no cap -- production training
    # uses the full split.
    max_train_subjects: int | None = Field(
        default=None,
        gt=0,
        description=(
            "If set, keep at most this many records in the train split "
            "(smoke/debug subsampling). None = full split."
        ),
    )
    max_val_subjects: int | None = Field(
        default=None,
        gt=0,
        description=(
            "If set, keep at most this many records in the validation split "
            "(smoke/debug subsampling). None = full split."
        ),
    )

    @property
    def scores_every_record(self) -> bool:
        """``validation_fraction: 1``: every record is validation and none trains."""
        return self.validation_fraction == 1.0

    @field_validator("site_file_name_pattern")
    @classmethod
    def _site_pattern_names_a_site(cls, value: str | None) -> str | None:
        if value is not None:
            compile_site_file_name_pattern(value)
        return value
