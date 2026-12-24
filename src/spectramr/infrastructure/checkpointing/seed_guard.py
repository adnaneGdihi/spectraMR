"""Refuse a checkpoint whose random streams the running seed handler cannot reproduce."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from spectramr.core.seed_streams import STREAM_SPECS
from spectramr.core.seeding import SEED_RULE_VERSION

logger = logging.getLogger(__name__)


class SeedRecordMissingError(RuntimeError):
    """The checkpoint predates the seed handler, so its streams cannot be reproduced."""


class SeedRuleMismatchError(RuntimeError):
    """The checkpoint was written under another seed rule version than the running one."""


def _changed_streams(recorded: dict[str, Any]) -> list[str]:
    """Streams whose derivation differs: absent from one side, or migrated on one side only."""
    now = {s.value: spec.migrated for s, spec in STREAM_SPECS.items()}
    then = {
        name: bool(rec.get("migrated")) for name, rec in (recorded.get("streams") or {}).items()
    }
    return sorted(n for n in now.keys() | then.keys() if now.get(n) != then.get(n))


def check_seed_record(meta: dict[str, Any], path: Path, *, validate_only: bool = False) -> None:
    """Raise unless ``meta.seeds`` exists and was written under the running rule version.

    Under ``validate_only`` both refusals become one warning: validation draws come from
    per-sample SeedPlan streams under the running rule, so there is no training stream to
    restore and the weights alone are loaded.
    """
    if "seeds" not in meta:
        if validate_only:
            logger.warning(
                "checkpoint %s has no meta.seeds record; validate-only loads its weights and "
                "its training streams are not restored (nothing to restore).",
                path,
            )
            return
        raise SeedRecordMissingError(
            f"checkpoint {path} has no meta.seeds record: it was written before the seed "
            "handler (seed rule 1.b1), so resuming it would silently change every random stream. "
            "Restart the run from scratch with the handler."
        )
    recorded = meta["seeds"]
    version = recorded.get("rule_version")
    if version == SEED_RULE_VERSION:
        return
    changed = _changed_streams(recorded)
    detail = f"streams whose derivation differs: {changed}" if changed else "no stream flag differs"
    if validate_only:
        logger.warning(
            "checkpoint %s was written under seed rule %r but this run uses %r (%s); "
            "validate-only loads its weights and its training streams are not restored.",
            path,
            version,
            SEED_RULE_VERSION,
            detail,
        )
        return
    raise SeedRuleMismatchError(
        f"checkpoint {path} was written under seed rule {version!r} but this run uses "
        f"{SEED_RULE_VERSION!r}; resuming would draw different random numbers ({detail}). "
        "Restart the run from scratch."
    )
