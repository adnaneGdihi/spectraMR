"""``static_loss_weight`` equals the raw ``lambda_*`` read wherever a builder used to read it raw."""

from __future__ import annotations

import pytest

from spectramr.config.schemas.loss import LossConfigSchema
from spectramr.models.losses.static_weight import static_loss_weight
from spectramr.models.losses.weights import build_loss_weight_table

_FIELDS = (
    ("physics", "lambda_physics_constraint"),
    ("evidential", "lambda_evidential"),
    ("gan", "lambda_adv"),
    ("gan", "lambda_gp"),
    ("gan", "lambda_cycle"),
    ("gan", "lambda_identity"),
    ("gan", "lambda_domain"),
    ("gan", "lambda_style"),
    ("gan", "lambda_diversity"),
    ("gan", "lambda_r1"),
)


def _cfg(**blocks) -> LossConfigSchema:
    return LossConfigSchema.model_validate(blocks)


def _section_default(section: str, field: str) -> float:
    from spectramr.models.losses.weights import _lambda_sections

    return float(dict(_lambda_sections())[section].model_fields[field].default)


@pytest.mark.parametrize(("section", "field"), [f for f in _FIELDS if f[1] != "lambda_style"])
def test_an_undeclared_term_weighs_its_schema_default(section, field):
    table = build_loss_weight_table(_cfg())
    assert static_loss_weight(table, field) == _section_default(section, field)


def test_a_name_two_sections_default_differently_is_not_section_safe():
    # gan.lambda_style defaults 1.0, reconstruction.lambda_style 0.0: the table cannot tell
    # which section a bare name was asked for, so a section-keyed reader must not use it.
    table = build_loss_weight_table(_cfg())
    assert _section_default("gan", "lambda_style") != static_loss_weight(table, "lambda_style")


@pytest.mark.parametrize(("section", "field"), _FIELDS)
def test_a_written_lambda_is_the_raw_value(section, field):
    cfg = _cfg(**{section: {field: 0.37}})
    table = build_loss_weight_table(cfg)
    assert static_loss_weight(table, field) == getattr(getattr(cfg, section), field) == 0.37


def test_a_written_zero_stays_zero_where_the_default_is_not():
    cfg = _cfg(gan={"lambda_adv": 0.0})
    assert static_loss_weight(build_loss_weight_table(cfg), "lambda_adv") == 0.0


def test_a_list_only_declaration_is_honoured():
    cfg = _cfg(policy={"output_domain": "image"}, image_losses=[{"name": "l1", "weight": 0.25}])
    assert static_loss_weight(build_loss_weight_table(cfg), "l1") == 0.25
