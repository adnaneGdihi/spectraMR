"""Diffusion Schema Coverage Tests.

PURPOSE:
DiffusionTrainingConfigSchema fields (sampler, prediction_type, noise_schedule,
degradation, etc.) are user-facing but the consuming strategy must actually read
them. This test suite:
  1. Verifies all schema fields are accessible (no AttributeError)
  2. Verifies DiffusionTrainingStrategy reads key fields at setup time
  3. Uses importlib inspection to detect fields that are defined but never
     referenced in the strategy source code
"""

from __future__ import annotations

import inspect
import re

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _strategy_source() -> str:
    """Return the source of every module of the strategies.diffusion package (both strategies)."""
    from tests.unit.infrastructure.training.strategies._diffusion_source import package_source

    return package_source()


def _graph_cold_strategy_source() -> str:
    """Source of the strategy the schema names as the only reader of the GraphCold knobs."""
    from spectramr.infrastructure.training.strategies.graph_cold_diffusion_strategy import (
        GraphColdDiffusionStrategy,
    )

    return inspect.getsource(GraphColdDiffusionStrategy)


# ---------------------------------------------------------------------------
# 1. DiffusionTrainingConfigSchema field accessibility
# ---------------------------------------------------------------------------


class TestDiffusionSchemaFieldAccessibility:
    """All DiffusionTrainingConfigSchema fields must be accessible via config."""

    EXPECTED_FIELDS = [
        "timesteps",
        "noise_schedule",
        "sampler",
        "sampling_steps",
        "cond_drop_prob",
        "guidance_scale",
        "type",
        "prediction_type",
        "degradation",
        "enforce_output_range",
        "lambda_mse",
        "condition_on_input",
    ]

    def test_condition_on_input_defaults_false(self):
        """The measurement-conditioning flag is a declared, validated bool that
        defaults off (every existing arm stays unconditional / byte-identical)."""
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        field = DiffusionTrainingConfigSchema.model_fields["condition_on_input"]
        assert field.default is False
        assert DiffusionTrainingConfigSchema().condition_on_input is False
        assert DiffusionTrainingConfigSchema(condition_on_input=True).condition_on_input is True

    @pytest.mark.parametrize("field_name", EXPECTED_FIELDS)
    def test_field_exists_in_schema(self, field_name: str):
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        assert field_name in DiffusionTrainingConfigSchema.model_fields, (
            f"DiffusionTrainingConfigSchema.{field_name} is missing.\n"
            "Either the field was removed from the schema (check consumer code still works) "
            "or this test's EXPECTED_FIELDS list needs updating."
        )

    @pytest.mark.parametrize("field_name", EXPECTED_FIELDS)
    def test_field_accessible_from_instance(self, field_name: str):
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        cfg = DiffusionTrainingConfigSchema()
        value = getattr(cfg, field_name, "_MISSING_")
        assert value != "_MISSING_", (
            f"DiffusionTrainingConfigSchema.{field_name} raises AttributeError on access."
        )

    def test_sampler_valid_values(self):
        """sampler field must accept the documented valid values."""
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        valid_samplers = ["ddpm", "ddim", "predictor_corrector", "dpm_solver"]
        for sampler in valid_samplers:
            cfg = DiffusionTrainingConfigSchema(sampler=sampler)
            assert cfg.sampler == sampler

    def test_prediction_type_valid_values(self):
        """prediction_type must accept documented values."""
        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        valid = ["epsilon", "sample", "v_prediction"]
        for pred_type in valid:
            cfg = DiffusionTrainingConfigSchema(prediction_type=pred_type)
            assert cfg.prediction_type == pred_type


# ---------------------------------------------------------------------------
# 2. DiffusionTrainingStrategy SOURCE references key config fields
# ---------------------------------------------------------------------------


class TestDiffusionStrategyConsumesSchemaFields:
    """DiffusionTrainingStrategy source must reference each schema field it is expected to use.

    These tests fail if a field is in the schema as a user-facing parameter
    but the strategy never reads it.
    """

    # (field_name_in_schema, search_term_in_strategy_source)
    # Only fields that DiffusionTrainingStrategy *actually* reads from config.training.diffusion
    EXPECTED_CONSUMPTIONS = [
        ("timesteps", "timesteps"),
        ("noise_schedule", "noise_schedule"),
    ]

    # Fields defined in schema but not yet consumed by the strategy (technical debt)
    # AUDITED: DiffusionTrainingStrategy reads: cold_diffusion, noise_schedule, num_timesteps, timesteps
    # It does NOT read: sampler, prediction_type, lambda_mse, cond_drop_prob, guidance_scale, etc.
    KNOWN_SCHEMA_ONLY_DIFFUSION_FIELDS = {
        "lambda_mse",  # SCHEMA_ONLY: used in config but not in strategy source
        "cond_drop_prob",  # Classifier-free guidance dropout — not yet wired
        "guidance_scale",  # CFG scale — not yet implemented in training loop
    }

    @pytest.mark.parametrize(
        "field_name,search_term",
        EXPECTED_CONSUMPTIONS,
        ids=[c[0] for c in EXPECTED_CONSUMPTIONS],
    )
    def test_field_referenced_in_strategy(self, field_name: str, search_term: str):
        """The diffusion strategy source must reference each expected field."""
        try:
            src = _strategy_source()
        except ImportError:
            pytest.skip("DiffusionTrainingStrategy not importable")

        assert search_term in src, (
            f"DiffusionTrainingStrategy does not reference '{search_term}' anywhere in its source.\n"
            f"Schema field '{field_name}' is user-facing but silently unused.\n"
            "Either implement it in the strategy or move it to KNOWN_SCHEMA_ONLY_DIFFUSION_FIELDS."
        )

    def test_known_schema_only_count_has_not_increased(self):
        """Track known unused diffusion fields to prevent silent proliferation."""
        try:
            src = _strategy_source()
        except ImportError:
            pytest.skip("DiffusionTrainingStrategy not importable")

        from spectramr.config.schemas.training.base import DiffusionTrainingConfigSchema

        all_fields = set(DiffusionTrainingConfigSchema.model_fields.keys())
        consumed_search_terms = {search for _, search in self.EXPECTED_CONSUMPTIONS}

        # A field is schema-only when neither diffusion strategy that reads this block
        # references it: the generic one, or GraphCold, which the schema validator
        # names as the sole reader of its own knobs.
        graph_src = _graph_cold_strategy_source()
        schema_only_fields = {
            field
            for field in all_fields
            if field not in consumed_search_terms and field not in src and field not in graph_src
        }

        new_schema_only = schema_only_fields - self.KNOWN_SCHEMA_ONLY_DIFFUSION_FIELDS
        assert not new_schema_only, (
            f"New schema-only diffusion fields detected (not referenced in strategy):\n"
            f"  {new_schema_only}\n"
            "Either implement them in DiffusionTrainingStrategy or add to "
            "KNOWN_SCHEMA_ONLY_DIFFUSION_FIELDS."
        )

    def test_the_ledger_has_no_stale_entries(self):
        """An entry a strategy now reads must leave the ledger, so it only shrinks."""
        sources = _strategy_source() + _graph_cold_strategy_source()
        stale = {
            f
            for f in self.KNOWN_SCHEMA_ONLY_DIFFUSION_FIELDS
            if re.search(rf"""(\.{f}\b|["']{f}["'])""", sources)
        }
        assert not stale, f"read by a diffusion strategy, delete from the ledger: {sorted(stale)}"

    def test_the_source_read_covers_every_module_of_the_package(self):
        """Planted: a field only the XDiffusion modules read must be found, an unread one must not."""
        sources = _strategy_source()
        assert "cross_modal" in sources
        assert "a_field_no_strategy_reads" not in sources

    def test_a_field_neither_strategy_reads_is_still_flagged(self):
        """Planted: widening the scan to GraphCold must not hide a genuinely unread field."""
        sources = _strategy_source() + _graph_cold_strategy_source()
        assert "rician_sigma_max" in _graph_cold_strategy_source()
        assert "a_field_no_strategy_reads" not in sources



# ---------------------------------------------------------------------------
# 3. LatentTrainingConfigSchema accessibility
# ---------------------------------------------------------------------------


class TestLatentSchemaFieldAccessibility:
    """LatentTrainingConfigSchema fields should all be accessible."""

    EXPECTED_FIELDS = [
        "latent_dim",
        "beta_kl",
        "commitment_weight",
        "codebook_weight",
        "n_embeddings",
        "embedding_dim",
        "anneal_kl_beta",
        "kl_beta_start",
        "kl_beta_end",
        "kl_anneal_steps",
        "lambda_kl",
        "lambda_vq",
        "lambda_commit",
        "temperature",
    ]

    @pytest.mark.parametrize("field_name", EXPECTED_FIELDS)
    def test_field_accessible(self, field_name: str):
        from spectramr.config.schemas.training.base import LatentTrainingConfigSchema

        cfg = LatentTrainingConfigSchema()
        value = getattr(cfg, field_name, "_MISSING_")
        assert value != "_MISSING_", (
            f"LatentTrainingConfigSchema.{field_name} missing or raises AttributeError"
        )


class TestTimestepSamplerValidator:
    """training.timestep_sampling_strategy is a closed vocabulary; unknown values raise (pitfall #9)."""

    @pytest.mark.parametrize("bad", ["linear_decay", "high_t_emphasis", "cosine_warm", "nope"])
    def test_unknown_sampler_refused_at_load(self, bad):
        from pydantic import ValidationError

        from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

        with pytest.raises(ValidationError, match="timestep_sampling_strategy"):
            TrainingStrategyConfigSchema(timestep_sampling_strategy=bad)

    @pytest.mark.parametrize("ok", ["uniform", "importance", "balanced_high_t"])
    def test_every_strategy_value_loads(self, ok):
        from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

        assert TrainingStrategyConfigSchema(timestep_sampling_strategy=ok).timestep_sampling_strategy == ok

    def test_schema_and_strategy_sampler_sets_agree(self):
        import typing

        from spectramr.config.schemas.training.base import TrainingStrategyConfigSchema

        try:
            from spectramr.infrastructure.training.strategies.diffusion.validation_keys import (
                _VALID_SAMPLING_STRATEGIES,
            )
        except Exception:  # pragma: no cover - torch-less env
            pytest.skip("diffusion strategy not importable")

        ann = TrainingStrategyConfigSchema.model_fields["timestep_sampling_strategy"].annotation
        literal = next(a for a in typing.get_args(ann) if a is not type(None))
        assert set(typing.get_args(literal)) == set(_VALID_SAMPLING_STRATEGIES)

    @pytest.mark.parametrize("name", ["dds", "dynamic_dps"])
    def test_score_posterior_samplers_are_registered(self, name):
        try:
            from spectramr.models.diffusion.samplers import SamplerRegistry
        except Exception:  # pragma: no cover - torch-less env
            pytest.skip("sampler registry not importable")

        assert SamplerRegistry.is_registered(name)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
