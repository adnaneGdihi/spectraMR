"""The knob-setting migration edits text; comments and neighbours must survive it."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "migrations" / "set_declared_knob.py"
_DOTTED, _VALUE = "data.collation.train_unequal_extents", "pad"


@pytest.fixture(scope="module")
def mig():
    spec = importlib.util.spec_from_file_location("_set_knob_mig", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _run(mig, tmp_path, text, apply=True):
    path = tmp_path / "arm.yaml"
    path.write_text(text)
    line = mig.process(path, _DOTTED, _VALUE, apply=apply, load_check=False)
    return line, path.read_text()


def test_appends_to_an_existing_collation_block(mig, tmp_path) -> None:
    text = (
        "data:\n  # why\n  collation:\n    strategy: image  # keep\n  loader:\n    batch_size: 4\n"
    )
    line, out = _run(mig, tmp_path, text)
    assert line.startswith("SET")
    assert out == (
        "data:\n  # why\n  collation:\n    strategy: image  # keep\n"
        "    train_unequal_extents: pad\n  loader:\n    batch_size: 4\n"
    )


def test_creates_the_collation_block_at_the_data_indent(mig, tmp_path) -> None:
    text = "data:\n    dataset_type: mrixfields\n    loader:\n        batch_size: 4\nmodel: {}\n"
    _, out = _run(mig, tmp_path, text)
    parsed = yaml.safe_load(out)
    assert parsed["data"]["collation"] == {"train_unequal_extents": "pad"}
    assert parsed["model"] == {} and parsed["data"]["loader"] == {"batch_size": 4}
    assert "    collation:\n        train_unequal_extents: pad\n" in out


def test_a_declared_value_is_left_alone(mig, tmp_path) -> None:
    text = "data:\n  collation:\n    train_unequal_extents: raise\n"
    line, out = _run(mig, tmp_path, text)
    assert line.startswith("OK") and out == text


def test_a_one_line_flow_parent_gains_the_key_and_keeps_its_comment(mig, tmp_path) -> None:
    text = "data:\n  collation: {strategy: image}  # why\n"
    line, out = _run(mig, tmp_path, text)
    assert line.startswith("SET")
    assert out == "data:\n  collation: {strategy: image, train_unequal_extents: pad}  # why\n"


def test_a_flow_style_ancestor_is_a_miss_not_an_edit(mig, tmp_path) -> None:
    text = "data: {collation: {strategy: image}}\n"
    line, out = _run(mig, tmp_path, text)
    assert line.startswith("MISS") and out == text


def test_dry_run_writes_nothing(mig, tmp_path) -> None:
    text = "data:\n  dataset_type: nifti_paired\n"
    line, out = _run(mig, tmp_path, text, apply=False)
    assert line.startswith("WOULD") and out == text


def test_no_trailing_newline_still_parses(mig, tmp_path) -> None:
    _, out = _run(mig, tmp_path, "data:\n  dataset_type: nifti_paired")
    assert yaml.safe_load(out)["data"]["collation"]["train_unequal_extents"] == "pad"


def test_unsharded_validation_is_declared_under_an_existing_loader_block(mig, tmp_path) -> None:
    text = "parallel:\n  strategy: fsdp\nvalidation:\n\n  loader:\n    shuffle: true\n"
    path = tmp_path / "arm.yaml"
    path.write_text(text)
    line = mig.process(
        path, "validation.loader.shard_across_ranks", "false", apply=True, load_check=False
    )
    assert line.startswith("SET")
    parsed = yaml.safe_load(path.read_text())
    assert parsed["validation"]["loader"] == {"shuffle": True, "shard_across_ranks": False}
