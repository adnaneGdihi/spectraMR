"""``logging.diagnostics.gradient_conflict``: off by default, strict, scope/module coupled."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.logging import LoggingConfigSchema
from spectramr.config.schemas.logging_diagnostics import (
    EmbeddingsConfigSchema,
    GradientConflictConfigSchema,
)


def test_default_is_off_and_mounted_under_logging() -> None:
    gc = LoggingConfigSchema().diagnostics.gradient_conflict
    assert (gc.enabled, gc.scope, gc.module, gc.max_terms) == (False, "all", None, 8)


def test_a_declared_block_loads() -> None:
    cfg = LoggingConfigSchema.model_validate(
        {
            "diagnostics": {
                "gradient_conflict": {"enabled": True, "scope": "module", "module": "enc"}
            }
        }
    )
    assert cfg.diagnostics.gradient_conflict.module == "enc"


@pytest.mark.parametrize(
    "block",
    [
        {"scope": "module"},  # module missing
        {"scope": "all", "module": "enc"},  # module without scope=module
        {"scope": "layer"},
        {"max_terms": 1},
        {"max_terms": 17},
        {"enable": True},  # a misspelt key is refused, not dropped
    ],
)
def test_invalid_blocks_raise(block: dict) -> None:
    with pytest.raises(ValidationError):
        GradientConflictConfigSchema.model_validate(block)


def test_an_unknown_diagnostic_is_refused() -> None:
    with pytest.raises(ValidationError):
        LoggingConfigSchema.model_validate({"diagnostics": {"loss_landscape": {}}})


def test_embeddings_default_off() -> None:
    e = LoggingConfigSchema().diagnostics.embeddings
    assert (e.enabled, e.every_n_passes, e.max_samples) == (False, 1, 2048)


@pytest.mark.parametrize(
    "block",
    [{"every_n_passes": 0}, {"max_samples": 0}, {"enable": True}, {"every_n_passes": "often"}],
)
def test_invalid_embeddings_blocks_raise(block: dict) -> None:
    with pytest.raises(ValidationError):
        EmbeddingsConfigSchema.model_validate(block)


def test_kspace_line_saliency_default_off_and_stamped_in_provenance() -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.logging.provenance import diagnostics_provenance

    logging_cfg = LoggingConfigSchema()
    knob = logging_cfg.diagnostics.kspace_line_saliency
    # null caps resolve per forward kind (kspace_line_saliency_settings.applied_settings).
    assert (knob.enabled, knob.max_slices, knob.line_stride, knob.chunk) == (False, None, None, 16)
    record = diagnostics_provenance(SimpleNamespace(logging=logging_cfg))
    assert record["declared"]["kspace_line_saliency"] == {
        "enabled": False,
        "max_slices": None,
        "line_stride": None,
        "chunk": 16,
        "cascade_rung": None,
    }


@pytest.mark.parametrize(
    "block",
    [{"max_slices": 0}, {"line_stride": 0}, {"chunk": 0}, {"cascade_rung": 0.5}, {"lines": "all"}],
)
def test_invalid_kspace_line_saliency_blocks_raise(block: dict) -> None:
    with pytest.raises(ValidationError):
        LoggingConfigSchema.model_validate({"diagnostics": {"kspace_line_saliency": block}})
