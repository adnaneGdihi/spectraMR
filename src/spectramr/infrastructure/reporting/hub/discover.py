"""Find the campaigns and run folders under a hub root.

A root is one of: a single run folder, a single campaign, or a folder of campaigns (with an
optional nested ``campaigns/`` mirror whose copies may have been re-inferred later).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)

ARCHIVED = re.compile(r"(_cancelled_|\.old_|_acs20_|_prefix_|_prev_)")
SKIP_CAMPAIGNS = {"paper_assets", "reports_logs"}


def read_json(path: Path) -> dict:
    """A JSON object from ``path``; ``{}`` (with a warning) when missing or unreadable."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        logger.warning("unreadable %s (%s)", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def campaign_kind(name: str) -> str:
    if "smoke" in name:
        return "smoke"
    return "archived" if ARCHIVED.search(name) else "current"


def is_run(d: Path) -> bool:
    """A run by the batch markers, or one that started (resolved config) and wrote nothing else."""
    from spectramr.infrastructure.reporting.batch import is_run_dir

    return is_run_dir(d) or (d / "resolved_config.json").exists()


def run_dirs(campaign_dir: Path) -> list[Path]:
    return sorted(d for d in campaign_dir.iterdir() if d.is_dir() and is_run(d))


def campaigns(root: Path) -> list[tuple[str, Path, list[Path], bool]]:
    """``(campaign, campaign_dir, run folders, primary)`` in harvest order.

    ``primary`` is False for the nested mirror, so its state file is not read twice.
    """
    if is_run(root):
        return [(root.parent.name, root.parent, [root], False)]
    if (root / "campaign_state.json").exists() or run_dirs(root):
        return [(root.name, root, run_dirs(root), True)]
    out = []
    for base, primary in ((root, True), (root / "campaigns", False)):
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            if d.is_dir() and d.name not in SKIP_CAMPAIGNS and d != root / "campaigns":
                out.append((d.name, d, run_dirs(d), primary))
    return out


def stale_state_rows(cdir: Path, campaign: str, seen_names: set[str]) -> list[dict]:
    """Arms the campaign state lists that left no run folder on disk."""
    state = read_json(cdir / "campaign_state.json")
    out = []
    for e in state.get("experiments", []):
        name = Path(e.get("output_dir") or "").name or e.get("name", "")
        if name and name not in seen_names:
            out.append(
                {
                    "id": f"{campaign}/{name}",
                    "campaign": campaign,
                    "kind": campaign_kind(campaign),
                    "name": name,
                    "status": f"not on disk ({e.get('status', 'unknown')})",
                    "error": e.get("error_message"),
                }
            )
    return out
