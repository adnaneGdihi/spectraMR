"""Submit-time refusals of values a campaign must declare itself (SPEC-LIFECYCLE-001 F4, F5).

No repository default exists for the held-out site or the source-retention tolerance: an absent or
placeholder value refuses the submit. Cost: host-side, once per submit, one raw YAML read per arm.
"""

from collections.abc import Mapping
from typing import Any

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.config.schemas.campaign_declared import PLACEHOLDER_PREFIX
from spectramr.config.schemas.enums import ConfigKind
from spectramr.core.metrics.metric_directions import resolve_direction
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.orchestration.lifecycle_preflight import ReadYaml

__all__ = [
    "refuse_anchor_without_source_retention",
    "refuse_unnamed_or_mismatched_site",
]


def _get(raw: Mapping[str, Any], path: str) -> Any:
    node: Any = raw
    for part in path.split("."):
        node = node.get(part) if isinstance(node, Mapping) else None
    return node


def _train_arms(config: CampaignConfigSchema, read_yaml: ReadYaml):
    for e in config.enabled_experiments:
        if e.kind == ConfigKind.TRAIN:
            yield e, read_yaml(e.config)


def refuse_anchor_without_source_retention(
    config: CampaignConfigSchema, read_yaml: ReadYaml
) -> None:
    """Refuse an arm with ``training.fine_tune.anchor`` when ``evaluation.source_retention`` is absent or unreadable.

    SPEC-LIFECYCLE-001 F5. The block names the metrics and ``max_drop``; every metric must have a
    declared direction in the metric registry, because a drop is a change toward worse.
    """
    anchored = [
        e.name
        for e, raw in _train_arms(config, read_yaml)
        if _get(raw, "training.fine_tune.anchor")
    ]
    if not anchored:
        return
    retention = config.evaluation.source_retention
    if retention is None:
        raise ConfigurationError(
            f"arms {anchored} set training.fine_tune.anchor, so campaign {config.name!r} must declare "
            "evaluation.source_retention {metrics: [...], max_drop: ...}; the repository has no default"
        )
    unknown = [m for m in retention.metrics if resolve_direction(m) is None]
    if unknown:
        raise ConfigurationError(
            f"evaluation.source_retention.metrics {unknown} have no declared direction in the metric registry"
        )


def refuse_unnamed_or_mismatched_site(config: CampaignConfigSchema, read_yaml: ReadYaml) -> None:
    """Refuse a placeholder site, and an arm whose ``test_sites``/``train_sites`` differ from ``evaluation.held_out_site``.

    SPEC-LIFECYCLE-001 F4. Nothing runs while a value starts with ``PLACEHOLDER_PREFIX``.
    """
    declared = config.evaluation.held_out_site
    if declared is not None and declared.startswith(PLACEHOLDER_PREFIX):
        raise ConfigurationError(
            f"evaluation.held_out_site is still the placeholder {declared!r}; name the held-out acquisition site"
        )
    for e, raw in _train_arms(config, read_yaml):
        for key in ("test_sites", "train_sites"):
            sites = _get(raw, f"data.split.{key}") or []
            if any(str(s).startswith(PLACEHOLDER_PREFIX) for s in sites):
                raise ConfigurationError(
                    f"{e.name!r}: data.split.{key} {sites} is still a placeholder"
                )
            if sites and declared is not None and list(sites) != [declared]:
                raise ConfigurationError(
                    f"{e.name!r}: data.split.{key} {sites} differs from evaluation.held_out_site {declared!r}"
                )
