"""The resolved-config artifact: one definition, owned by the audit layer.

``resolved_config.json`` answers "what did this config actually resolve to, and
what did the declaration lose on the way there?". That is an **audit** question,
so the artifact is defined here rather than inside the training pipeline, and both
surfaces call this module:

* ``cli/app.py::_audit_one`` emits it pre-flight, before any GPU time is spent,
* ``pipelines/train.py`` deposits a copy in the run directory, so a bundle stays
  self-describing without the audit having to have been run.

Why the definition moved out of ``train.py``. The audit resolves a config through
exactly the same ``_finalize_from_dict`` path as training, so it *computes* every
substitution the ledger records and then threw them all away, because the audit
had no output file: its report goes to stdout, and under ``--json`` to a pipe. The
one surface whose entire job is to catch problems before a run was the one leaving
no artifact, so a config's drops were only discoverable after committing to the
run. Meanwhile the shape lived in a hand-rolled dict inside the pipeline, where
the audit could not reach it.

Two surfaces hand-rolling the same artifact is how the two disjoint validation
stacks happened (``bootstrap`` runs one validator set, ``_audit_one`` another,
neither aware of the other). One producer cannot drift from itself.

**Train still writes its copy.** Making the audit the *only* writer would break
``infrastructure/reporting/cohort_ablation.py::_read_resolved_config``, which
reads ``<arm_dir>/resolved_config.json`` out of run output directories, and would
leave any un-audited run with no record of its own configuration.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "FACTS_KEY",
    "FAILURE_SENTINEL_NAME",
    "LR_SCHEDULE_KEY",
    "RESOLVED_CONFIG_NAME",
    "build_resolved_config_payload",
    "recorded_run_seed",
    "resolved_config_run_name",
]

RESOLVED_CONFIG_NAME = "resolved_config.json"
FAILURE_SENTINEL_NAME = "_ledger_write_FAILED.json"


#: The additive top-level key holding the run's declared (unset-excluded) config.
DECLARED_KEY = "_declared"

LR_SCHEDULE_KEY = "_lr_schedule"  #: the LR schedule the run actually builds

#: The arm's facts (``plan_facts.extract_facts``); underscore-led, so outside the fingerprint.
FACTS_KEY = "_facts"

#: ``data.source.root`` as read (the resolved path), as declared and its base token. The rebuild
#: reads ``root``; ``declared`` and ``base`` are provenance and feed only the plan digest.
DATA_ROOT_KEY = "_data_root"

#: Present when the run applied ``adapters.post_model`` (PR #3632, 2026-11-06). A
#: snapshot without it declared post_model / pre_metric steps that never ran.
ADAPTER_CONTRACT_KEY = "_adapter_contract"
ADAPTER_CONTRACT_VERSION = 2

#: The artifact's file name, as ``write_resolved_config`` writes it.
RESOLVED_CONFIG_FILENAME = "resolved_config.json"


def resolved_config_beside(checkpoint_path: str | Path | None) -> Path | None:
    """The run's ``resolved_config.json`` next to a checkpoint, or ``None``.

    Training writes the artifact into the run directory and the checkpoints
    into that directory or its ``checkpoints/`` child, so the checkpoint's own
    directory is tried first and its parent second.
    """
    if checkpoint_path is None:
        return None
    here = Path(checkpoint_path).expanduser().resolve().parent
    for directory in (here, here.parent):
        candidate = directory / RESOLVED_CONFIG_FILENAME
        if candidate.is_file():
            return candidate
    return None


def recorded_run_seed(path: str | Path) -> int | None:
    """``run.seed`` of a resolved-config artifact; None when it declares none, ValueError when not an int."""
    seed = (json.loads(Path(path).read_text()).get("run") or {}).get("seed")
    if seed is None:
        return None
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"{path} declares a non-integer run.seed: {seed!r}")
    return seed


def has_declared_block(path: str | Path) -> bool:
    """Whether the artifact at ``path`` carries a non-empty ``_declared`` block.

    Artifacts written before 2026-09-03 do not; the inference resolver falls
    back to the training YAML for them instead of refusing the run.
    """
    try:
        payload = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    declared = payload.get(DECLARED_KEY) if isinstance(payload, dict) else None
    return isinstance(declared, dict) and bool(declared)




def resolved_config_run_name(run_id: str) -> str:
    """The run-id-qualified sibling of :data:`RESOLVED_CONFIG_NAME`.

    A function rather than an f-string at the write site so the spelling has one
    owner: readers that want a specific run's config must be able to build the
    name without re-deriving it, and a second derivation is how two surfaces
    disagree about the same filename.
    """
    return f"resolved_config_run_{run_id}.json"


def build_resolved_config_payload(
    settings: Any,
    *,
    run_id: str | None = None,
    health_report: Any = None,
    ledger_source: str = "resolved_config_artifact",
) -> dict[str, Any]:
    """The canonical payload: the resolved config plus its ``_ledger`` block.

    ``_ledger`` is an additive top-level key, deliberately not a per-key
    annotation tree: ``cohort_ablation.py`` reads ``metadata.tags.*`` as raw
    scalars, and an inline shadow tree would break every existing consumer.

    Also the only place the config health report is persisted.
    ``validate_config_health`` runs on every training run and already classifies
    findings under ``category="silent_fallback"``, but its report was only
    ``log_summary()``-ed and then dropped, so a run's own fallback findings
    vanished the moment it started.
    """
    from spectramr.core.execution_ledger import ExecutionLedger

    payload: dict[str, Any] = (
        settings.model_dump(mode="json") if hasattr(settings, "model_dump") else {}
    )
    _stamp_resolved_schedule(settings, payload)
    _stamp_applied_density_power(settings, payload)
    _stamp_facts(settings, payload)
    ledger = ExecutionLedger.current_or_begin(source=ledger_source)
    if health_report is not None:
        ledger.attach_health_report(health_report)
    # Hand the ledger the config's own schema tier so `_ledger` carries a
    # LABELLED version fact beside its own file-format `schema_version`. The
    # audit's --json report keeps `_ledger` and drops the config around it
    # (cli/app.py::_audit_ledger_block), so without this the tier is absent from
    # that payload entirely and the bare `schema_version: 2` was the only
    # version in sight -- next to a `metadata.version` of "6.0" surfacing inside
    # a substitution, which read as the two contradicting each other.
    payload[ADAPTER_CONTRACT_KEY] = ADAPTER_CONTRACT_VERSION
    payload["_ledger"] = ledger.to_dict(
        run_id=run_id, config_version=_declared_config_version(payload)
    )
    if hasattr(settings, "model_dump"):
        # The run's DECLARED config: every key the YAML (plus any -O override)
        # set, none of the schema defaults the resolved dump above materialises.
        # ``TrainingSettings.model_validate`` of this block re-runs the same
        # validation the run ran and yields the resolved settings again -- the
        # full dump does not round-trip, because cross-field validators read a
        # materialised default as a declaration (``parallel.deepspeed.compile``
        # is the first to refuse). ``predict`` rebuilds from this block (#1379).
        payload[DECLARED_KEY] = settings.model_dump(mode="json", exclude_unset=True)
    _stamp_data_root(settings, payload)
    return payload


def _stamp_data_root(settings: Any, payload: dict[str, Any]) -> None:
    from spectramr.shared.utils.path_normalizer import PathNormalizer

    source = getattr(getattr(settings, "data", None), "source", None)
    if source is None:
        return
    declared, base = PathNormalizer.declared_form(source.root)
    payload[DATA_ROOT_KEY] = {"root": str(source.root), "declared": declared, "base": base}


def _stamp_resolved_schedule(settings: Any, payload: dict[str, Any]) -> None:
    """Replace a defaulted ``lr_scheduler_strategy`` (never built from, #662) by the
    scheduler actually built, so the dump cannot report a constant LR as cosine (#2760)."""
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.scheduler_resolution import resolved_schedule_record

    optimization, dumped = getattr(settings, "optimization", None), payload.get("optimization")
    if optimization is None or not isinstance(dumped, dict):
        return
    # The audit builds this payload for every arm: record an unresolvable scheduler, never raise.
    try:
        payload[LR_SCHEDULE_KEY] = record = resolved_schedule_record(settings)
    except ConfigurationError as exc:
        payload[LR_SCHEDULE_KEY] = {"unresolved": str(exc)}
        return
    if "lr_scheduler_strategy" not in getattr(optimization, "model_fields_set", ()):
        dumped["lr_scheduler_strategy"] = record["scheduler"]


def _stamp_applied_density_power(settings: Any, payload: dict[str, Any]) -> None:
    """Replace each mask-process block's dumped ``density_power`` by the value the resolver applies.

    The dump carries the schema's 2.0 for an arm that declares none, while the resolver runs
    1.6. A block no mask process is resolved from keeps its dump: the score-field strategy
    reads the schema value itself, so 2.0 is what it applies.
    """
    from spectramr.infrastructure.validation.mask_process_surfaces import mask_process_surfaces
    from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

    acquisition = getattr(getattr(settings, "data", None), "acquisition", None)
    axis = getattr(acquisition, "phase_encode_axis", None)
    for path, block, overrides in mask_process_surfaces(settings):
        dumped: Any = payload
        for key in path.split("."):
            dumped = dumped.get(key) if isinstance(dumped, dict) else None
        if block is None or not isinstance(dumped, dict):
            continue
        # The audit builds this payload for every arm; the build raises on the same conflict.
        try:
            resolved = resolve_undersampling_kwargs(block, overrides, phase_encode_axis=axis)
        except ValueError as exc:
            logger.warning("[resolved_config] %s.density_power left as dumped: %s", path, exc)
            continue
        applied = resolved["schedule_kwargs"].get("density_power")
        if applied is not None:
            dumped["density_power"] = applied


def _stamp_facts(settings: Any, payload: dict[str, Any]) -> None:
    """Stamp the arm's facts; a failed extraction is recorded and logged, never raised."""
    try:
        from spectramr.infrastructure.validation.plan_facts import extract_facts

        payload[FACTS_KEY] = extract_facts(settings).to_json()
    except Exception as exc:  # the artifact must not kill a run start or an audit
        logger.error(
            "[resolved_config] arm facts could not be extracted; %s records the error: %s",
            FACTS_KEY,
            exc,
            exc_info=True,
        )
        payload[FACTS_KEY] = {"error": f"{type(exc).__name__}: {exc}"}


def _declared_config_version(payload: dict[str, Any]) -> str | None:
    """Read the config's schema tier off a dumped ``TrainingSettings`` payload.

    ``run.config_version`` is the ONLY authored spelling: ``TrainingSettings``
    moves a root-level ``config_version`` into the ``run`` block before binding
    and raises if the file authored it inside ``run`` itself, so post-dump the
    tier lives at exactly one path. Returns ``None`` rather than guessing when
    the payload is not a settings dump (the in-memory-config test paths), so an
    absent tier reads as "not stated", never as a fabricated one.
    """
    run_block = payload.get("run")
    if isinstance(run_block, dict):
        version = run_block.get("config_version")
        if version is not None:
            return str(version)
    return None
