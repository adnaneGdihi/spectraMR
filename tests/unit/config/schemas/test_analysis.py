"""The shape of an analysis YAML."""

import pytest
from pydantic import ValidationError

from spectramr.config.schemas.analysis import AnalysisConfig, AnalysisInput

STEP = {"name": "smooth"}


def test_a_step_is_known_by_its_id_or_name() -> None:
    config = AnalysisConfig(output="o", steps=[STEP, {**STEP, "id": "again"}])
    assert [s.key for s in config.steps] == ["smooth", "again"]
    with pytest.raises(ValidationError, match="frozen"):
        config.device = "cpu"  # ty: ignore[invalid-assignment]


@pytest.mark.parametrize(
    "change,says",
    [
        ({"steps": [STEP, STEP]}, r"repeat: \['smooth'\]; give repeated steps an id"),
        ({"inputs": {"smooth": {"kind": "json", "path": "a"}}}, r"repeat: \['smooth'\]"),
        ({"inputs": {"a.b": {"kind": "json", "path": "a"}}}, "may not hold a dot"),
        ({"steps": [{**STEP, "id": "a/b"}]}, "pattern"),
        ({"steps": []}, "at least 1"),
        ({"colour": "red"}, "Extra inputs"),
    ],
)
def test_refusals(change, says) -> None:
    with pytest.raises(ValidationError, match=says):
        AnalysisConfig(**({"output": "o", "steps": [STEP]} | change))


@pytest.mark.parametrize("given", [{}, {"path": "a", "paths": ["b"]}])
def test_an_input_names_one_source(given) -> None:
    with pytest.raises(ValidationError, match="path or a non-empty paths"):
        AnalysisInput(kind="volume", **given)
    assert AnalysisInput(kind="volume", paths=["a", "b"]).files == ("a", "b")
    assert AnalysisInput(kind="volume", path="a").files == ("a",)
