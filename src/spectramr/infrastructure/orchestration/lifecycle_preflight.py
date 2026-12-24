"""Submit-time legal-order check of a campaign (SPEC-LIFECYCLE-001 X3).

``CampaignOrchestrator.submit_campaign`` calls it ONCE, right after ``CampaignConfigSchema.from_yaml``
and before any directory or script is written, so a real submit and ``--dry-run`` (the same code
path with a dry SLURM backend) both refuse an illegal order before anything is generated.
"""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from spectramr.config.io import read_yaml_dict
from spectramr.config.schemas.campaign import CampaignConfigSchema, checkpoint_parents_of
from spectramr.config.schemas.enums import ConfigKind, LifecycleStage
from spectramr.config.schemas.evaluation_protocol import MIN_SEEDS
from spectramr.config.schemas.lifecycle_order import LEGAL_PREDECESSORS
from spectramr.config.schemas.renames import canonical_override_path
from spectramr.infrastructure.checkpoint_ops.registry import get_checkpoint_op
from spectramr.infrastructure.checkpoint_ops.stage_of import lifecycle_stage_of

ReadYaml = Callable[[str], Mapping[str, Any]]


class LifecycleOrderError(ValueError):
    """A campaign wires stages in an order ``LEGAL_PREDECESSORS`` forbids, or a source in a shape it forbids."""


class SeedCountError(ValueError):
    """A seed ablation axis sweeps fewer than ``MIN_SEEDS`` distinct seeds."""


def arm_yaml_reader(resolve: Callable[[str], str]) -> ReadYaml:
    """Read an arm's raw YAML; a missing file reads as ``{}`` because the submitter reports it."""

    def read(config: str) -> Mapping[str, Any]:
        path = Path(resolve(config))
        return read_yaml_dict(path) if path.is_file() else {}

    return read


def _refuse_too_many_sources(here: str, raw: Mapping[str, Any], n_parents: int) -> None:
    """An operation arm's injected parents are its sources; more than its ``max_sources`` is refused."""
    name = raw.get("operation")
    if not isinstance(name, str):
        return
    limit = getattr(get_checkpoint_op(name).cls, "max_sources", None)
    if limit is not None and n_parents > limit:
        raise LifecycleOrderError(
            f"{here} lists {n_parents} checkpoint_from sources; operation {name!r} takes at most {limit}"
        )


def refuse_illegal_order(config: CampaignConfigSchema, read_yaml: ReadYaml) -> None:
    """Raise ``LifecycleOrderError`` for the first illegal edge, naming both arms and their stages.

    SPEC-LIFECYCLE-001 X3. Checks every ``checkpoint_from`` edge and every ``depends_on`` pair of the
    sequential stage groups (a depends_on pair with no checkpoint_from carries no weights but is
    still checked, as the design rules). Refuses: a child stage whose parent stage is not in
    ``LEGAL_PREDECESSORS[child]``; a parent of stage ``evaluate``; a root arm that is an operation; a
    list-valued ``checkpoint_from`` on a ``kind: train`` arm; a stage that resolves to ``tune``. A
    stage comes from ``lifecycle_stage_of(kind, read_yaml(arm.config))``; an arm whose config is
    absent or whose strategy declares no stage takes no part in an edge. Host-side once per submit,
    one raw YAML read per arm; not measured (no model, no device).
    """
    groups = {g.name: g for g in config.stage_groups}
    stages: dict[tuple[str, str], LifecycleStage | None] = {}
    for g in config.stage_groups:
        for a in g.experiments:
            raw = read_yaml(a.config)
            stages[(g.name, a.name)] = lifecycle_stage_of(a.kind, raw) if raw else None

    def label(group: str, arm: Any) -> str:
        stage = stages[(group, arm.name)]
        return f"{arm.name!r} (stage group {group!r}, stage {stage.value if stage else 'unset'})"

    def check(parent: tuple[str, Any], child: tuple[str, Any]) -> None:
        ps, cs = stages[(parent[0], parent[1].name)], stages[(child[0], child[1].name)]
        if ps is None or cs is None:
            return
        if ps is LifecycleStage.EVALUATE or ps not in LEGAL_PREDECESSORS[cs]:
            legal = sorted(s.value for s in LEGAL_PREDECESSORS[cs])
            raise LifecycleOrderError(
                f"illegal stage order: {label(*child)} follows {label(*parent)}; "
                f"a {cs.value} arm may follow {legal}"
            )

    for group in config.stage_groups:
        for arm in group.experiments:
            here = label(group.name, arm)
            ref = arm.checkpoint_from
            if stages[(group.name, arm.name)] is LifecycleStage.TUNE:
                raise LifecycleOrderError(
                    f"{here} is a tune stage; tuning is `spectramr hpo`, not a stage group"
                )
            if isinstance(ref, list) and arm.kind == ConfigKind.TRAIN:
                raise LifecycleOrderError(
                    f"{here} lists several checkpoint_from sources; only an operation merges"
                )
            if arm.kind == ConfigKind.OPERATION and ref is None and not group.depends_on:
                raise LifecycleOrderError(
                    f"{here} is an operation with no parent checkpoint to act on"
                )
            if arm.kind == ConfigKind.OPERATION:
                _refuse_too_many_sources(here, read_yaml(arm.config), len(checkpoint_parents_of(ref)))
            for parent_ref in checkpoint_parents_of(ref):
                parent = next(
                    a for a in groups[parent_ref.stage].experiments if a.name == parent_ref.experiment
                )
                check((parent_ref.stage, parent), (group.name, arm))
            for dep in group.depends_on:
                for parent in groups[dep].experiments:
                    check((dep, parent), (group.name, arm))


def refuse_too_few_seeds(config: CampaignConfigSchema) -> None:
    """Raise ``SeedCountError`` for an ablation axis on a seed path with fewer than ``MIN_SEEDS`` values.

    A seed axis is one whose canonical ``config_path`` ends in ``seed`` (``run.seed``,
    ``data.split.few_shot.seed``). Distinct values are counted; the error names the axis and the count.
    Host-side once per submit, no I/O; not measured.
    """
    for axis in config.ablation_axes:
        path = canonical_override_path(axis.config_path)
        if path.rsplit(".", 1)[-1] != "seed":
            continue
        n = len({repr(v) for v in axis.values})
        if n < MIN_SEEDS:
            raise SeedCountError(
                f"ablation axis {axis.config_path!r} sweeps {n} seed(s) {list(axis.values)}; "
                f"at least {MIN_SEEDS} are required"
            )
