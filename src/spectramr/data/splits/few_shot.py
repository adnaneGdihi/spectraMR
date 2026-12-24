"""Few-shot training subsets: ``data.split.few_shot.{num_subjects, seed}`` (SPEC-LIFECYCLE-001 F8).

The protocol trains on 1, 5 and 20 subjects of a target domain at fixed seeds. The subjects
are drawn from the train split after test sites are held out, in the crate call that splits
(``select={"few_shot": (n, seed)}``, see ``site_split_apply.side_select``); for one pool and one
seed the subsets are nested. This module owns the seed's origin and the provenance stamp.

``max_train_subjects`` is a different knob: a smoke cap that keeps the first ``N`` subjects in
index order (the crate's ``caps``). The crate refuses the two together.

Cost: host-side, once per run at loader build, never per step.
"""

from typing import Literal, TypedDict

__all__ = [
    "FewShotError",
    "FewShotStamp",
    "few_shot_seed",
    "require_few_shot_route",
]


class FewShotError(ValueError):
    """A few-shot declaration that cannot be honoured."""


SeedOrigin = Literal["explicit", "derived"]


class FewShotStamp(TypedDict):
    """``split_provenance["few_shot"]``: enough to redraw and verify the subset.

    ``pool_sha256`` is ``split_guard.records_digest`` of the record table the drawing crate call
    read (the manifest pool, or both pre-split sides); with the partition stamp's strategy and
    seed it pins the train pool. It is only deterministic when every record has a subject or
    file key.
    """

    num_subjects: int
    seed: int
    #: ``explicit`` when ``data.split.few_shot.seed`` was set, ``derived`` when the SeedPlan gave it.
    seed_origin: SeedOrigin
    pool_sha256: str
    selected: list[str]


def few_shot_seed(declared: int | None, derived: int | None) -> tuple[int, SeedOrigin]:
    """The draw seed and its origin: a declared ``few_shot.seed`` wins over the SeedPlan's.

    ``derived`` is ``SeedPlan.split_seed("few_shot", dataset_type)``, resolved by the director.

    Raises:
        FewShotError: neither is given, so the draw has no seed.
    """
    if declared is not None:
        return declared, "explicit"
    if derived is None:
        raise FewShotError(
            "data.split.few_shot.seed is unset and no SeedPlan-derived seed reached the load "
            "site: build through DataPipelineDirector, or declare the seed."
        )
    return derived, "derived"


def require_few_shot_route(dataset_type: str) -> None:
    """Refuse ``few_shot`` on a dataset type that builds its own split.

    SPEC-LIFECYCLE-001 F8.

    Raises:
        FewShotError: ``dataset_type`` is in ``self_indexed_dataset_types()``; no manifest
            load site exists to apply the draw.

    Cost: host-side, once per run at loader build.
    """
    from spectramr.data.builders.dataset_instantiator import self_indexed_dataset_types

    if dataset_type in self_indexed_dataset_types():
        raise FewShotError(
            f"data.split.few_shot is not applied on dataset_type={dataset_type!r}: it builds "
            "its own split, so no load site could draw the few-shot subjects."
        )
