"""Submit-time admission of a campaign's ``protocol`` block (SPEC-LIFECYCLE-001 U8, H9).

Cost: host-side once per submit, one raw YAML read per enabled train arm. The H6 seed floor, shift tags
and effective robustness are read at evaluate time by ``campaign_protocol.apply_protocol``.
"""

from collections.abc import Mapping

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.config.schemas.enums import ConfigKind
from spectramr.config.schemas.evaluation_protocol import EvaluationProtocolSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.orchestration.campaign_seed_pooling import seed_members
from spectramr.infrastructure.orchestration.hallucination_admission import (
    refuse_arm_without_hallucination_metric,
)
from spectramr.infrastructure.orchestration.lifecycle_preflight import ReadYaml
from spectramr.infrastructure.orchestration.protocol_declared_values import (
    refuse_anchor_without_source_retention,
    refuse_unnamed_or_mismatched_site,
)
from spectramr.infrastructure.orchestration.protocol_preflight import (
    refuse_lpft_without_plain_baseline,
)


def refuse_protocol_without_classical_baseline(
    protocol: EvaluationProtocolSchema, arms: Mapping[str, object]
) -> None:
    """With non-empty ``shift_axes``, need a ``classical_baselines`` arm whose model class is ``parameter_free``.

    ``arms`` maps experiment name to its model class. SPEC-LIFECYCLE-001 H9. Host-side once per
    campaign; not measured.
    """
    if not protocol.shift_axes:
        return
    free = [
        n
        for n in protocol.classical_baselines
        if getattr(arms.get(n), "parameter_free", False) is True
    ]
    if not free:
        raise ConfigurationError(
            f"protocol.shift_axes {[a.value for a in protocol.shift_axes]} needs a classical_baselines "
            f"arm whose model is parameter_free; classical_baselines={protocol.classical_baselines}"
        )


def refuse_ensembles_without_seed_replicates(
    protocol: EvaluationProtocolSchema,
    seeds_per_group: Mapping[str, int],
    compute_uncertainty: bool,
) -> None:
    """Each ``ensembles`` spec needs a replicate group of at least 2 seeds, and uncertainty evaluation on.

    SPEC-LIFECYCLE-001 U6. Host-side once per campaign; not measured.
    """
    if not protocol.ensembles:
        return
    if not compute_uncertainty:
        raise ConfigurationError("protocol.ensembles need evaluation.compute_uncertainty: true.")
    short = {
        e.name: seeds_per_group.get(e.replicate_group, 0)
        for e in protocol.ensembles
        if seeds_per_group.get(e.replicate_group, 0) < 2
    }
    if short:
        raise ConfigurationError(
            f"protocol.ensembles need a replicate group of at least 2 seeds; seeds found per "
            f"ensemble {short}; groups with seeds: {sorted(seeds_per_group)}"
        )


def _model_classes(config: CampaignConfigSchema, read_yaml: ReadYaml) -> dict[str, type]:
    """Model class of each ``classical_baselines`` arm; a name that is no enabled arm raises."""
    from spectramr.models.init_registry import populate_model_registry
    from spectramr.models.registry import get_model_class

    arms = {e.name: e for e in config.enabled_experiments}
    names = config.protocol.classical_baselines
    if unknown := [n for n in names if n not in arms]:
        raise ConfigurationError(
            f"protocol.classical_baselines names {unknown}, which are not enabled arms of "
            f"{config.name!r}; available: {sorted(arms)}"
        )
    if names:
        populate_model_registry()
    classes: dict[str, type] = {}
    for name in names:
        model = read_yaml(arms[name].config).get("model") or {}
        model_type = model.get("model_type") if isinstance(model, Mapping) else None
        if not model_type:
            raise ConfigurationError(f"classical baseline {name!r} declares no model.model_type")
        classes[name] = get_model_class(str(model_type))
    return classes


def refuse_protocol_violations(config: CampaignConfigSchema, read_yaml: ReadYaml) -> None:
    """Raise for an unpaired LP-FT arm or a missing F5/F4 declaration (every campaign), and, under ``protocol``, for an arm with no hallucination metric (U8), no classical baseline (H9) or an ensemble without seeds (U6).

    U8 applies to every enabled train arm; ``read_yaml`` returns an arm's raw YAML mapping.
    """
    refuse_lpft_without_plain_baseline(config)
    refuse_anchor_without_source_retention(config, read_yaml)
    refuse_unnamed_or_mismatched_site(config, read_yaml)
    if config.protocol is None:
        return
    seeded: dict[str, int] = {}
    for m in seed_members(config.enabled_experiments).values():
        seeded[m.group] = seeded.get(m.group, 0) + 1
    refuse_ensembles_without_seed_replicates(
        config.protocol, seeded, config.evaluation.compute_uncertainty
    )
    for e in config.enabled_experiments:
        if e.kind != ConfigKind.TRAIN:
            continue
        if raw := read_yaml(e.config):  # a missing config is the submitter's to report
            refuse_arm_without_hallucination_metric({**raw, "name": e.name})
    refuse_protocol_without_classical_baseline(config.protocol, _model_classes(config, read_yaml))
