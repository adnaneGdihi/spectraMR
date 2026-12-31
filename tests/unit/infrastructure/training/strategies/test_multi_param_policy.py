import types

import torch

from spectramr.config.schemas.training.scan_policy import ScanPolicySchema
from spectramr.infrastructure.training.strategies.multi_param_policy import (
    mask_scan_seconds,
    score_policies,
)
from spectramr.infrastructure.training.strategies.multi_param_terms import averages_of


def test_scan_seconds_counts_the_sampled_lines():
    mask = torch.zeros(1, 2, 4, 4)
    mask[0, 0, 0, 1:3] = 1
    mask[0, 1, 1:3] = 1
    protocols = [(500, 15, 0), (4000, 90, 0)]
    assert mask_scan_seconds(mask, protocols, [1, 1]).tolist() == [[0.5, 8.0]]
    assert mask_scan_seconds(mask, protocols, averages_of([{"averages": 3}, {}])).tolist() == [
        [1.5, 8.0]
    ]


def test_policies_spend_the_budget_and_report_their_scans(monkeypatch):
    maps = {"t1_ms": 800.0, "t2_ms": 80.0, "pd": 0.5, "adc": 8e-4}

    def network(observed, present):
        b, _, h, w = observed.shape
        out = {k: torch.full((b, 1, h, w), v) for k, v in maps.items()}
        return out | {f"{k}_log_var": torch.zeros(b, 1, h, w) for k in maps}

    row = {"TR_ms": torch.tensor([1000.0]), "TE_ms": torch.tensor([15.0])}
    batch = {
        "acquisition_params": [{**row, "b_s_per_mm2": torch.tensor([0.0])}] * 3,
        "contrast_mask": torch.ones(1, 3, 4, 4),
        "acquisition_vector": torch.full((1, 3, 12), 0.01),
        "lesion_mask": torch.zeros(1, 1, 4, 4),
        **{k: torch.full((1, 1, 4, 4), v) for k, v in maps.items()},
    }
    cfg = types.SimpleNamespace(
        parameters=["t1", "t2", "pd", "adc"],
        likelihood="laplace",
        scan_policy=ScanPolicySchema(policies=["greedy", "fixed", "random"], budget_s=8.0),
    )
    strategy = types.SimpleNamespace(
        _mp_cfg=cfg,
        env=types.SimpleNamespace(generator=network),
        _contrast_inputs=lambda _: {},
        config=None,
    )
    plan = types.SimpleNamespace(stream_bits=lambda *a, **k: 3)
    monkeypatch.setattr(
        "spectramr.infrastructure.training.strategies.multi_param_policy.SeedPlan",
        types.SimpleNamespace(from_settings=lambda _: plan),
    )
    out = score_policies(strategy, torch.ones(1, 3, 4, 4), batch)
    for name in ("greedy", "fixed", "random"):
        assert out[f"val_policy_{name}_seconds"] == 8.0
        assert out[f"val_policy_{name}_scans"] == 2
        assert out[f"val_policy_{name}_error"] == 0
    assert out["val_policy_fixed_share1"] == 1 and out["val_policy_fixed_share2"] == 0
