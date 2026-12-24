"""The reference-template parser: depth convention, option spans, option values."""

from __future__ import annotations

from spectramr.config.schemas.reference_template import (
    build_schema,
    constrained,
    parse_template,
    parse_values,
)


def test_the_comment_marker_contributes_no_depth():
    lines = ["a:", "  b: 1", "#   c: 2", "  # d: 3", "#   e:", "#     f: 4"]
    assert set(parse_template(lines)) == {"a", "a.b", "a.c", "a.d", "a.e", "a.e.f"}
    assert parse_template(lines)["a.c"]["live"] is False


def test_a_list_item_key_sits_two_columns_right_of_its_dash():
    lines = ["a:", "  - b: 1", "    c: 2", "#   - d: 3"]
    assert set(parse_template(lines)) == {"a", "a.b", "a.c", "a.d"}


def test_an_option_comment_is_attached_with_its_line_span():
    lines = ["a:", "  # options: 'x',", "  #          'y'", "  b: 'x'", "  c: 'z'  # options: 'z'"]
    parsed = parse_template(lines)
    assert parse_values(parsed["a.b"]["options"]) == ["x", "y"]
    assert parsed["a.b"]["options_span"] == (1, 3)
    assert parsed["a.c"]["options_span"] == (4, 5)
    assert parsed["a"]["options_span"] is None


def test_a_pointer_is_not_a_value_list():
    assert parse_values("see MODEL_REGISTRY") is None
    assert parse_values("null, 'a'") == [None, "a"]


def test_the_schema_reports_closed_vocabularies_with_defaults_and_lists():
    schema = build_schema()
    assert "subjects" in schema["data.split.type"]["choices"]
    assert schema["losses.image_losses"]["is_list"] is True
    assert "losses.image_losses.role" in constrained(schema)
