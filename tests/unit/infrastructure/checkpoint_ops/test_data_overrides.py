"""SPEC-LIFECYCLE-001 X3: the manifest paths an operation YAML may override."""

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from spectramr.infrastructure.checkpoint_ops import data_overrides as do

READ = {"calibration_index_path", "test_index_path"}


def test_a_declared_manifest_path_is_accepted():
    data = {"source": {"calibration_index_path": "c.json", "test_index_path": "t.json"}}
    assert do.source_overrides(data, read_by_loaders=READ) == data["source"]


def test_an_empty_block_overrides_nothing():
    assert do.source_overrides({}, read_by_loaders=READ) == {}


@pytest.mark.parametrize(
    ("data", "match"),
    [
        ({"split": "x"}, "only hold `source:`"),
        ({"source": {"index_path": "a.json"}}, "cannot be overridden"),
        ({"source": {"test_index_path": "t.json"}}, "read by none"),
        ({"source": {"calibration_index_path": ""}}, "non-empty path"),
    ],
)
def test_anything_else_raises_naming_the_entry(data, match):
    read = {"calibration_index_path"} if "test_index_path" in str(data) else READ
    with pytest.raises(ValueError, match=match):
        do.source_overrides(data, read_by_loaders=read)


class _Src(BaseModel):
    index_path: str = "train.json"
    calibration_index_path: str | None = None


class _Data(BaseModel):
    source: _Src = _Src()


class _Settings(BaseModel):
    data: _Data = _Data()


def test_apply_returns_a_copy_and_leaves_the_frozen_original_alone():
    base = _Settings()
    out = do.apply_source_overrides(base, {"calibration_index_path": "c.json"})
    assert out.data.source.calibration_index_path == "c.json"
    assert out.data.source.index_path == "train.json"
    assert base.data.source.calibration_index_path is None
    assert do.apply_source_overrides(base, {}) is base


def test_apply_works_on_a_plain_namespace_free_settings_only():
    with pytest.raises(AttributeError):
        do.apply_source_overrides(SimpleNamespace(data=SimpleNamespace(source=None)), {"a": "b"})
