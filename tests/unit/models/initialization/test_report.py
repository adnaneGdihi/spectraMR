"""``InitializationReport.to_dict`` and the initial-weights hash."""

from __future__ import annotations

import json

import torch
from torch import nn

from spectramr.models.initialization.report import InitializationReport, initial_weights_sha256


def _odd_model() -> nn.Module:
    torch.manual_seed(0)
    model = nn.Module()
    model.lin = nn.Linear(3, 2)
    model.scalar = nn.Parameter(torch.tensor(0.5))
    model.cplx = nn.Parameter(torch.randn(2, dtype=torch.complex64))
    model.brain = nn.Parameter(torch.randn(3).to(torch.bfloat16))
    return model


def test_hash_covers_zero_dim_complex_and_bfloat16_parameters() -> None:
    model = _odd_model()
    digest = initial_weights_sha256(model)
    assert len(digest) == 16 and digest == initial_weights_sha256(model)
    with torch.no_grad():
        model.scalar.add_(1.0)
    assert initial_weights_sha256(model) != digest


def test_hash_ignores_registration_order() -> None:
    a, b = nn.Module(), nn.Module()
    w1, w2 = torch.ones(2), torch.zeros(2)
    a.x, a.y = nn.Parameter(w1.clone()), nn.Parameter(w2.clone())
    b.y, b.x = nn.Parameter(w2.clone()), nn.Parameter(w1.clone())
    assert initial_weights_sha256(a) == initial_weights_sha256(b)


def test_to_dict_is_json_ready() -> None:
    report = InitializationReport(
        role="generator",
        scheme="kaiming_normal",
        resolved={"targets": ("conv", "linear"), "gain": 1.41},
        stream_seed=6721,
        reinitialised={"Linear": 2},
        reinitialised_numel=8,
        skipped={"protected": ("proj.1.weight",)},
        protected={"proj.1": "zero gate"},
        initial_weights_sha256="0" * 16,
    )
    out = json.loads(json.dumps(report.to_dict()))
    assert out["resolved"]["targets"] == ["conv", "linear"]
    assert out["skipped"] == {"protected": ["proj.1.weight"]}
    assert out["protected"] == {"proj.1": "zero gate"}


def test_unhashable_reason_names_meta_and_lazy_parameters() -> None:
    from spectramr.models.initialization.report import unhashable_reason

    assert unhashable_reason(nn.Linear(2, 2)) is None
    with torch.device("meta"):
        assert "meta device" in unhashable_reason(nn.Linear(2, 2))
    assert "uninitialised lazy" in unhashable_reason(nn.LazyLinear(2))
