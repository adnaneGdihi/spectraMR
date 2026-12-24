"""Rebuild a run's settings from its frozen ``resolved_config.json`` and re-grade from it.

Split out of :mod:`spectramr.infrastructure.validation.resolved_config_artifact`, which
keeps the artifact's definition and payload builder.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

from spectramr.infrastructure.validation.resolved_config_artifact import (
    ADAPTER_CONTRACT_KEY,
    DECLARED_KEY,
    RESOLVED_CONFIG_FILENAME,
    has_declared_block,
    resolved_config_beside,
)

logger = logging.getLogger(__name__)

__all__ = [
    "regrade_artifact",
    "regrade_declared",
    "regrade_settings",
    "settings_from_resolved_config",
]

_UNAPPLIED_ADAPTER_HOOKS = ("post_model", "pre_metric")


def settings_from_resolved_config(path: str | Path) -> Any:
    """Rebuild the run's ``TrainingSettings`` from the artifact's declared block.

    Raises ``ValueError`` when the artifact predates the block: the resolved
    dump it holds does not re-validate (see ``build_resolved_config_payload``),
    so the caller must fall back to the training YAML explicitly.

    This is the one place a run's snapshot becomes settings again, so it alone
    drops keys retired (``removals.py``) after the run was written, with one
    warning naming each. Nothing read such a key, so the rebuilt run is the run
    that trained; an authored YAML still has the key refused. A ``model_kwargs`` key
    that left the namespace (Article 8.3) is relocated by :func:`_relocate_model_kwargs`.
    Any other key the schema refuses, a moved one included, still raises.
    """
    from spectramr.config.schemas.removals import strip_removed_keys
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.builders.model_kwarg_child_lift import (
        lift_base_diffusion_field,
        lift_denoising_field,
        lift_flat_backbone_type,
    )

    payload = json.loads(Path(path).read_text())
    declared = payload.get(DECLARED_KEY) if isinstance(payload, dict) else None
    if not isinstance(declared, dict) or not declared:
        raise ValueError(
            f"{path} carries no {DECLARED_KEY!r} block (written before 2026-09-03), so the "
            "run's settings cannot be rebuilt from it; pass the training YAML with "
            "--config and --from-yaml."
        )
    if payload.get(ADAPTER_CONTRACT_KEY) is None:
        declared = _drop_unapplied_adapter_hooks(declared, path)
    declared = lift_base_diffusion_field(lift_denoising_field(declared, path), path)
    declared = lift_flat_backbone_type(declared, path)
    declared, dropped = strip_removed_keys(declared)
    if dropped:
        logger.warning(
            "[config] %s declares %d key(s) removed since the run was written; they are "
            "dropped, and the rebuilt settings are unchanged because nothing read them: %s",
            path,
            len(dropped),
            "; ".join(f"`{rec.legacy}` (removed {rec.since}: {rec.reason})" for rec in dropped),
        )
    declared = _drop_unread_patch_val_sampler(declared, path)
    settings = TrainingSettings.model_validate(declared)
    from spectramr.models.init_registry import populate_model_registry

    # Config validation no longer populates; the kwarg judges below read other names.
    populate_model_registry()
    lifted = _relocate_model_kwargs(declared, settings, path)
    rebuilt = settings if lifted is declared else TrainingSettings.model_validate(lifted)
    return _restore_declared_root(rebuilt, payload, path)


def _restore_declared_root(settings: Any, payload: dict[str, Any], path: str | Path) -> Any:
    """Put the record's declared root and base back on the rebuilt settings, for the plan digest.

    The root that is read stays the resolved path the run read, whatever the cwd now is. An
    artifact written before the record keeps that resolved path as its declared form.

    Raises:
        ValueError: the record names a different root than the rebuilt settings read.
    """
    from spectramr.infrastructure.validation.resolved_config_artifact import DATA_ROOT_KEY
    from spectramr.shared.utils.path_normalizer import DeclaredPath

    record = payload.get(DATA_ROOT_KEY)
    if record is None:
        return settings
    source = settings.data.source
    if not isinstance(record, dict) or record.get("root") != str(source.root):
        raise ValueError(
            f"{path}: {DATA_ROOT_KEY} {record!r} does not name the root the rebuilt settings "
            f"read ({str(source.root)!r}); the artifact is inconsistent."
        )
    root = DeclaredPath(str(source.root), record["declared"], record["base"])
    data = settings.data.model_copy(update={"source": source.model_copy(update={"root": root})})
    return settings.model_copy(update={"data": data})


def _relocate_model_kwargs(declared: dict[str, Any], settings: Any, path: str | Path) -> dict:
    """Lift a pre-Article-8.3 snapshot's misplaced ``model_kwargs`` to their owners."""
    from spectramr.infrastructure.builders.model_kwarg_snapshot_lift import (
        relocate_snapshot_model_kwargs,
    )

    return relocate_snapshot_model_kwargs(declared, settings, path)


def _drop_unapplied_adapter_hooks(declared: dict[str, Any], path: str | Path) -> dict[str, Any]:
    """Drop the adapter hooks no strategy applied when this pre-contract run trained."""
    adapters = declared.get("adapters")
    if not isinstance(adapters, dict):
        return declared
    hooks = [h for h in _UNAPPLIED_ADAPTER_HOOKS if adapters.get(h)]
    if not hooks:
        return declared
    logger.warning(
        "[config] %s declares %s, which were never applied before 2026-11-06 (#3632); they "
        "are dropped so the rebuilt run is the run that trained.",
        path,
        ", ".join(f"adapters.{h}" for h in hooks),
    )
    kept = {k: v for k, v in adapters.items() if k not in hooks}
    return {**declared, "adapters": kept}


def _drop_unread_patch_val_sampler(declared: dict[str, Any], path: str | Path) -> dict[str, Any]:
    """Drop a pre-full-only ``data.modes.val`` that is not ``full`` from a run snapshot.

    Runs written before validation became full-only (2026-11-06) declare
    ``modes.val.sampler.type: uniform``; validation always ran on full volumes, so the
    block never took effect. An authored YAML still has it refused at load.
    """
    modes = (declared.get("data") or {}).get("modes")
    val = modes.get("val") if isinstance(modes, dict) else None
    if not isinstance(val, dict) or (val.get("sampler") or {}).get("type", "uniform") == "full":
        return declared
    declared = copy.deepcopy(declared)
    del declared["data"]["modes"]["val"]
    logger.warning(
        "[config] %s declares data.modes.val with sampler.type %r, which validation never "
        "read (it always ran on full volumes); the block is dropped from the rebuilt settings.",
        path,
        (val.get("sampler") or {}).get("type", "uniform"),
    )
    return declared


def regrade_artifact(checkpoint_path: str | Path | None) -> Path:
    """The frozen ``resolved_config.json`` a re-grade of ``checkpoint_path`` must build from.

    A held-out re-grade must score the checkpoint under the pipeline it trained with, so its
    settings come only from the run's own artifact; the arm's YAML may have been edited since and
    is never read in its place. A missing or pre-``_declared`` artifact raises.
    """
    if checkpoint_path is None or str(checkpoint_path) in ("auto", "if-present"):
        raise ValueError(
            f"a re-grade needs an explicit checkpoint path to find the run's frozen config, got "
            f"{checkpoint_path!r}."
        )
    artifact = resolved_config_beside(checkpoint_path)
    here = Path(checkpoint_path).expanduser().resolve().parent
    if artifact is None:
        raise FileNotFoundError(
            f"no {RESOLVED_CONFIG_FILENAME} in {here} or {here.parent}: the run that wrote "
            f"{checkpoint_path} left no frozen config, so the pipeline it trained under is "
            "unknown and the arm's YAML is not substituted for it."
        )
    if not has_declared_block(artifact):
        raise ValueError(
            f"{artifact} carries no {DECLARED_KEY!r} block (written before 2026-09-03), so the "
            f"settings {checkpoint_path} trained under cannot be rebuilt; the arm's YAML is not "
            "substituted for them."
        )
    return artifact


def regrade_declared(checkpoint_path: str | Path | None) -> tuple[dict[str, Any], Path]:
    """The declared config a re-grade of ``checkpoint_path`` runs under (unvalidated), and its artifact."""
    artifact = regrade_artifact(checkpoint_path)
    return json.loads(artifact.read_text())[DECLARED_KEY], artifact


def regrade_settings(checkpoint_path: str | Path | None) -> tuple[Any, Path]:
    """The settings a re-grade of ``checkpoint_path`` runs under, and the artifact they came from."""
    artifact = regrade_artifact(checkpoint_path)
    return settings_from_resolved_config(artifact), artifact
