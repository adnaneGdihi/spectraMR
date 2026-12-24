"""``docs/lifecycle_reference.rst`` must be generated from the registries (SPEC-LIFECYCLE-001 X10).

Modelled on ``test_key_reference_is_current.py``.
"""

import importlib.util
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[3]
_GENERATOR = _REPO_ROOT / "tools" / "docs" / "generate_lifecycle_reference.py"


def _load():
    spec = importlib.util.spec_from_file_location("_lifecycle_ref", _GENERATOR)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def gen():
    return _load()


def test_the_generator_exists_and_targets_a_docs_page(gen) -> None:
    assert callable(gen.render) and callable(gen.main)
    assert gen.OUTPUT == _REPO_ROOT / "docs" / "lifecycle_reference.rst"


def test_the_inputs_the_page_is_built_from_are_non_empty() -> None:
    """Anti-vacuity: a page rendered from empty registries would equal an empty file."""
    from spectramr.infrastructure.training.strategies.strategy_settings import STRATEGY_BLOCKS
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory
    from spectramr.infrastructure.validation.witness import get_witness_registry

    assert len(TrainingStrategyFactory.STRATEGY_CLASS_PATHS) > 100
    assert len(get_witness_registry()) > 10
    for schema in STRATEGY_BLOCKS.values():
        assert schema.model_json_schema()["properties"]


def test_the_committed_page_is_current(gen) -> None:
    expected = gen.render()
    assert gen.OUTPUT.read_text() == expected


def test_the_page_lists_every_strategy_with_its_stage_and_required_witnesses(gen) -> None:
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    text = gen.render()
    for key in TrainingStrategyFactory.STRATEGY_CLASS_PATHS:
        line = next(ln for ln in text.splitlines() if f"``{key}``" in ln)
        assert "stage=" in line and "witnesses=" in line, key


def test_the_page_lists_every_registered_witness(gen) -> None:
    from spectramr.infrastructure.validation.witness import get_witness_registry

    text = gen.render()
    for witness in get_witness_registry().all():
        assert f"``{witness.name}``" in text, witness.name


def test_the_page_embeds_the_json_schema_of_each_strategy_block(gen) -> None:
    import json
    import textwrap

    from spectramr.infrastructure.training.strategies.strategy_settings import STRATEGY_BLOCKS

    text = gen.render()
    for name, schema in STRATEGY_BLOCKS.items():
        body = json.dumps(schema.model_json_schema(), indent=2, sort_keys=True)
        # reST needs the literal block indented by 3 spaces; the content is otherwise exact.
        assert textwrap.indent(body, "   ") in text, name


def test_a_stale_page_fails_check(gen, tmp_path) -> None:
    stale = tmp_path / "lifecycle_reference.rst"
    stale.write_text("a page that predates the last registered strategy\n")
    assert gen.main(["--check", "--output", str(stale)]) == 1


def test_a_current_page_passes_check(gen, tmp_path) -> None:
    page = tmp_path / "lifecycle_reference.rst"
    page.write_text(gen.render())
    assert gen.main(["--check", "--output", str(page)]) == 0
