"""Tests for the low-rank + sparse (RPCA) training sub-schema.

Regression for the 2026-05-31 unwired-knob audit finding: the five RPCA
hyperparameters (tau_low_rank, tau_sparse, lambda_nuclear, lambda_sparse,
lambda_consistency) were hard-coded as ``LowRankSparseStrategy`` class
attributes with no schema, no mount on ``TrainingStrategyConfigSchema`` — so they could not be set from YAML
(CLAUDE.md pitfalls #9 / #15).

These tests assert (a) the sub-block mounts and validates, (b) a distinctive
YAML value survives validation, (c) out-of-range / extra values raise rather
than degrade.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema
from spectramr.config.schemas.training.low_rank_sparse import (
    LowRankSparseTrainingConfigSchema,
)


class TestLowRankSparseSchema:
    def test_defaults_equal_historical_literals(self):
        s = LowRankSparseTrainingConfigSchema()
        assert s.tau_low_rank == 0.05
        assert s.tau_sparse == 0.05
        assert s.lambda_nuclear == 1e-3
        assert s.lambda_sparse == 1e-2
        assert s.lambda_consistency == 1e-3

    def test_distinctive_value_flows_through(self):
        # The whole point of wiring the knob: a YAML value is preserved.
        s = LowRankSparseTrainingConfigSchema(lambda_nuclear=0.4242)
        assert s.lambda_nuclear == 0.4242

    @pytest.mark.parametrize(
        "field",
        [
            "tau_low_rank",
            "tau_sparse",
            "lambda_nuclear",
            "lambda_sparse",
            "lambda_consistency",
        ],
    )
    def test_negative_value_raises(self, field):
        # pitfall #9: out-of-range must raise at load time, never degrade.
        with pytest.raises(ValidationError):
            LowRankSparseTrainingConfigSchema(**{field: -1.0})

    def test_extra_forbidden(self):
        with pytest.raises(ValidationError):
            LowRankSparseTrainingConfigSchema(bogus_knob=1.0)

    def test_subblock_mounts_on_training_strategy_schema(self):
        assert "low_rank_sparse" in TrainingStrategyConfigSchema.model_fields
        cfg = TrainingStrategyConfigSchema(
            low_rank_sparse={"lambda_nuclear": 0.123}
        )
        assert cfg.low_rank_sparse is not None
        assert cfg.low_rank_sparse.lambda_nuclear == 0.123
