"""The settings an inference run uses: the run's ``resolved_config.json`` or the YAML.

Lives in ``infrastructure`` so that every inference reader (``infer``, ``export``,
campaign evaluation) resolves settings the same way without importing ``pipelines``.
"""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from spectramr.config.overrides import apply_overrides
from spectramr.config.settings import TrainingSettings
from spectramr.core.execution_ledger import ExecutionLedger
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.validation.reverse_override import (
    reverse_source,
    with_reverse_override,
)

logger = logging.getLogger(__name__)

#: The inference-command spelling of ``model.model_kwargs.legacy_checkpoint_timesteps``.
LEGACY_TIMESTEPS_FLAG = "--legacy-checkpoint-timesteps"


def legacy_override_defects(settings_dump: Mapping[str, Any], value: object) -> list[str]:
    """Why ``--legacy-checkpoint-timesteps <value>`` cannot apply to this settings dump.

    The horizon is :func:`settings_horizon`'s: a run's ``model_kwargs`` copy when its
    declared block carries one, else ``training.diffusion.timesteps``.
    """
    # Lazy: ``models.generators`` imports the whole generator registry (~4 s).
    from spectramr.infrastructure.checkpointing.horizon_evidence import settings_horizon
    from spectramr.models.generators.kspace_horizon_stamp import legacy_timesteps_defects

    horizon = settings_horizon(settings_dump)
    if horizon is None:
        return [
            f"{LEGACY_TIMESTEPS_FLAG} asserts a checkpoint's timestep ladder, but this arm's "
            "settings declare no timesteps (training.diffusion.timesteps or "
            "model.model_kwargs) to check it against."
        ]
    return legacy_timesteps_defects(value, horizon)


def legacy_timesteps_override(value: int) -> str:
    """The ``--override`` that carries ``--legacy-checkpoint-timesteps`` into the settings."""
    from spectramr.models.generators.kspace_horizon_stamp import LEGACY_TIMESTEPS_KNOB

    return f"model.model_kwargs.{LEGACY_TIMESTEPS_KNOB}={value}"


def with_legacy_timesteps(settings: TrainingSettings, value: int | None) -> TrainingSettings:
    """``settings`` asserting an unstamped checkpoint's ladder ``value``; raises when it cannot."""
    if value is None:
        return settings
    defects = legacy_override_defects(settings.model_dump(mode="json"), value)
    if defects:
        raise ConfigurationError(defects[0])
    return apply_overrides(settings, [legacy_timesteps_override(value)])


#: The inference-command spelling of ``model.model_kwargs.kspace_pe_gap_rule``.
PE_GAP_RULE_FLAG = "--pe-gap-rule"
_KSPACE_MODEL_TYPE = "kspace_cold_diffusion"


def pe_gap_override_defects(
    model_type: object, model_kwargs: Mapping[str, Any], value: object
) -> list[str]:
    """Why ``--pe-gap-rule <value>`` cannot apply to this arm's model (empty = legal)."""
    # Lazy: ``models.generators`` imports the whole generator registry (~4 s).
    from spectramr.models.generators.kspace_cold_diffusion_generator import built_geometry_planes
    from spectramr.models.generators.kspace_geometry_stamp import pe_gap_rule_defects

    # Another model type builds no pe_gap plane, whatever its model_kwargs say.
    planes = built_geometry_planes(model_kwargs) if model_type == _KSPACE_MODEL_TYPE else ()
    return pe_gap_rule_defects(value, planes)


def pe_gap_rule_override(value: str) -> str:
    """The ``--override`` that carries ``--pe-gap-rule`` into the settings."""
    from spectramr.models.generators.kspace_geometry_stamp import PE_GAP_RULE_KNOB

    return f"model.model_kwargs.{PE_GAP_RULE_KNOB}={value}"


def with_pe_gap_rule(settings: TrainingSettings, value: str | None) -> TrainingSettings:
    """``settings`` building the pe_gap plane under rule ``value``; raises when it cannot."""
    if value is None:
        return settings
    model = settings.model
    defects = pe_gap_override_defects(model.model_type, model.model_kwargs or {}, value)
    if defects:
        raise ConfigurationError(f"{PE_GAP_RULE_FLAG} {value}: {defects[0]}")
    return apply_overrides(settings, [pe_gap_rule_override(value)])


def scored_part(config: object) -> str:
    """The checkpoint part validation graded: the EMA shadow when the arm trains one.

    A file from an EMA arm without a shadow makes ``weights`` raise, which is the
    intended refusal: the live generator there is not the model that was selected.
    """
    ema = getattr(config, "ema", None)
    return "ema" if ema is not None and ema.enabled else "generator"


def resolve_inference_settings(
    config_path: Path | str | None,
    checkpoint_path: Path | str | None,
    *,
    from_yaml: bool = False,
    legacy_checkpoint_timesteps: int | None = None,
    pe_gap_rule: str | None = None,
    reverse_mode: str | None = None,
    reverse_observed_input: str | None = None,
) -> tuple[TrainingSettings, dict[str, Any]]:
    """The settings an inference run uses, and where they came from.

    Precedence (#1379, the corpus review's T0.13): the run's own
    ``resolved_config.json`` beside the checkpoint wins, because it holds what
    the training run declared after every override; the training YAML is read
    only when ``from_yaml`` is set or no artifact exists. When both exist and
    the YAML disagrees with the artifact, the top-level blocks that differ are
    logged at WARNING and recorded in the source, so a predict run cannot
    silently score under a config the checkpoint never trained under.

    ``legacy_checkpoint_timesteps`` (``--legacy-checkpoint-timesteps``) asserts the
    ladder of an unstamped checkpoint; it is applied to whichever settings won and
    recorded in ``source``. ``pe_gap_rule`` (``--pe-gap-rule``) selects the rule the
    ``pe_gap`` geometry plane is built with, the same way. ``reverse_mode`` and
    ``reverse_observed_input`` (``--reverse-mode`` / ``--reverse-observed-input``) override the
    reverse loop (:mod:`~spectramr.infrastructure.validation.reverse_override`), the same way.

    Returns ``(settings, source)`` where ``source`` is
    ``{"kind": "resolved_config" | "yaml", "path": ..., ...}``.
    """
    settings, source = _resolve(config_path, checkpoint_path, from_yaml=from_yaml)
    if legacy_checkpoint_timesteps is not None:
        settings = with_legacy_timesteps(settings, legacy_checkpoint_timesteps)
        source["legacy_checkpoint_timesteps"] = legacy_checkpoint_timesteps
    if pe_gap_rule is not None:
        settings = with_pe_gap_rule(settings, pe_gap_rule)
        source["pe_gap_rule"] = pe_gap_rule
    settings = with_reverse_override(settings, reverse_mode, reverse_observed_input)
    source.update(reverse_source(reverse_mode, reverse_observed_input))
    return settings, source


def _resolve(
    config_path: Path | str | None,
    checkpoint_path: Path | str | None,
    *,
    from_yaml: bool,
) -> tuple[TrainingSettings, dict[str, Any]]:
    from spectramr.infrastructure.validation.resolved_config_artifact import (
        has_declared_block,
        resolved_config_beside,
    )
    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )

    artifact = resolved_config_beside(checkpoint_path)
    # An artifact written before the ``_declared`` block cannot rebuild the
    # settings; every run directory on the cluster is in that state today, so
    # the documented ``infer --config ...`` command must keep working there:
    # the YAML is used and the artifact's age is reported, never a refusal.
    predates = artifact is not None and not has_declared_block(artifact)
    if from_yaml or artifact is None or predates:
        if config_path is None or not Path(config_path).exists():
            raise FileNotFoundError(
                "inference needs its settings: pass --config <training YAML>, or run against "
                "a checkpoint whose run directory holds a resolved_config.json with a "
                "`_declared` block"
                + (
                    f" ({artifact} predates that block, written before 2026-09-03)"
                    if predates
                    else (
                        f" (none beside {checkpoint_path})" if checkpoint_path is not None else ""
                    )
                )
                + ("; --from-yaml was set" if from_yaml else "")
                + "."
            )
        settings = TrainingSettings.from_yaml(str(config_path))
        source: dict[str, Any] = {
            "kind": "yaml",
            "path": str(config_path),
            "resolved_config": str(artifact) if artifact is not None else None,
        }
        if predates and not from_yaml:
            source["resolved_config_predates_declared"] = True
            logger.warning(
                "[config] %s predates the `_declared` block (written before 2026-09-03) and cannot "
                "rebuild the run's settings; inference uses %s. Re-running training rewrites the "
                "artifact with the block.",
                artifact,
                config_path,
            )
        return settings, source
    settings = settings_from_resolved_config(artifact)
    source = {"kind": "resolved_config", "path": str(artifact), "yaml": None}
    if config_path is not None and Path(config_path).exists():
        source["yaml"] = str(config_path)
        from_artifact = settings.model_dump(mode="json")
        # A comparison copy only: recording it would double the run's ledger.
        with ExecutionLedger.suspended():
            from_file = TrainingSettings.from_yaml(str(config_path)).model_dump(mode="json")
        diverging = sorted(
            key
            for key in set(from_artifact) | set(from_file)
            if from_artifact.get(key) != from_file.get(key)
        )
        if diverging:
            source["diverging_blocks"] = diverging
            logger.warning(
                "[config] %s and %s disagree in %s; inference uses the run's resolved config. "
                "Pass --from-yaml to score under the YAML instead.",
                artifact,
                config_path,
                diverging,
            )
    return settings, source


def _describe_inference_source(
    config_path: Path | str | None,
    checkpoint_path: Path | str | None,
    from_yaml: bool,
    legacy_checkpoint_timesteps: int | None = None,
    pe_gap_rule: str | None = None,
    reverse_mode: str | None = None,
    reverse_observed_input: str | None = None,
) -> dict[str, Any]:
    """The ``source`` :func:`resolve_inference_settings` would report, without loading."""
    source = _describe(config_path, checkpoint_path, from_yaml)
    if legacy_checkpoint_timesteps is not None:
        source["legacy_checkpoint_timesteps"] = legacy_checkpoint_timesteps
    if pe_gap_rule is not None:
        source["pe_gap_rule"] = pe_gap_rule
    source.update(reverse_source(reverse_mode, reverse_observed_input))
    return source


def _describe(
    config_path: Path | str | None, checkpoint_path: Path | str | None, from_yaml: bool
) -> dict[str, Any]:
    from spectramr.infrastructure.validation.resolved_config_artifact import (
        has_declared_block,
        resolved_config_beside,
    )

    artifact = resolved_config_beside(checkpoint_path)
    predates = artifact is not None and not has_declared_block(artifact)
    if from_yaml or artifact is None or predates:
        source: dict[str, Any] = {
            "kind": "yaml",
            "path": str(config_path),
            "resolved_config": str(artifact) if artifact else None,
        }
        if predates and not from_yaml:
            source["resolved_config_predates_declared"] = True
        return source
    return {
        "kind": "resolved_config",
        "path": str(artifact),
        "yaml": str(config_path) if config_path else None,
    }
