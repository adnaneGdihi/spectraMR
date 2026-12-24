"""``campaign.protocol`` applied to an evaluated campaign: seeds, shift tags, effective robustness.

Host-side, once per evaluation. Without a protocol block nothing here runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from spectramr.config.schemas.campaign import CampaignConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.orchestration.campaign_seed_pooling import SeedMember
from spectramr.infrastructure.reporting.evaluation_protocol import (
    effective_robustness,
    n_seeds_column,
    refuse_final_with_fewer_seeds,
    stamp_shift_tuple,
)

#: Metrics bounded in (0, 1), fitted on the logit scale for effective robustness.
BOUNDED_UNIT_INTERVAL = frozenset({"ssim", "ms_ssim"})


def _seed_rows(arms: list[str], members: dict[str, SeedMember]) -> list[dict[str, Any]]:
    rows = [{"method": m.group, "seed": m.seed} for m in members.values()]
    return rows + [
        {"method": a, "seed": 0} for a in arms if a not in {m.group for m in members.values()}
    ]


def _effective_robustness(
    leaderboard: pd.DataFrame, campaign: CampaignConfigSchema, metrics: list[str]
) -> dict[str, Any]:
    protocol = campaign.protocol
    path = Path(protocol.id_report)
    if not path.is_file():
        raise ConfigurationError(f"protocol.id_report {path} does not exist")
    id_rows = pd.DataFrame(json.loads(path.read_text())["leaderboard"])
    out: dict[str, Any] = {}
    for metric in metrics:
        ood = leaderboard[leaderboard["metric"] == metric].set_index("experiment")["mean"]
        ident = id_rows[id_rows["metric"] == metric].set_index("experiment")["mean"]
        shared = [e for e in ood.index if e in ident.index]
        res = effective_robustness(
            {e: float(ident[e]) for e in shared},
            {e: float(ood[e]) for e in shared},
            tuple(protocol.effective_robustness_baselines),
            bounded_unit_interval=metric.removeprefix("val_") in BOUNDED_UNIT_INTERVAL,
        )
        out[metric] = {"er": res.er, "slope": res.slope, "intercept": res.intercept}
    return out


def apply_protocol(
    report: Any, campaign: CampaignConfigSchema, members: dict[str, SeedMember], metrics: list[str]
) -> None:
    """Refuse an under-seeded final campaign, add seed and shift columns, compute ER; stamp the block."""
    protocol = campaign.protocol
    board = report.leaderboard
    arms = list(dict.fromkeys(board["experiment"]))
    seeded = n_seeds_column(_seed_rows(arms, members))
    n_seeds = {r["method"]: (r["n_seeds"], r["under_seeded"]) for r in seeded}
    # A classical baseline has no seed: the floor counts trained arms only.
    trained = [a for a in arms if a not in protocol.classical_baselines]
    refuse_final_with_fewer_seeds(protocol, {a: n_seeds[a][0] for a in trained})
    rows = []
    for rec in board.to_dict("records"):
        rec["n_seeds"], rec["under_seeded"] = n_seeds[rec["experiment"]]
        rec["under_seeded"] &= rec["experiment"] not in protocol.classical_baselines
        if protocol.test_shift is not None:
            rec = stamp_shift_tuple(rec, protocol.test_shift)
        rows.append(rec)
    report.leaderboard = pd.DataFrame(rows)
    report.protocol = {"declared": protocol.model_dump(mode="json")}
    if protocol.effective_robustness_baselines:
        report.protocol["effective_robustness"] = _effective_robustness(
            report.leaderboard, campaign, metrics
        )
