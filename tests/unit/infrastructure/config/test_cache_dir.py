"""``_create_cache_dir`` names the knob that owns an uncreatable cache directory."""

from __future__ import annotations

import pytest

from spectramr.infrastructure.config.cache_dir import CacheDirectoryError, _create_cache_dir


def test_creates_the_directory(tmp_path):
    target = tmp_path / "a" / "b"
    _create_cache_dir("TORCH_HOME", str(target), framework_value=str(target))
    assert target.is_dir()


def test_an_uncreatable_root_names_the_root_knob(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(CacheDirectoryError, match="cache root"):
        _create_cache_dir("SPECTRAMR_CACHE_ROOT", str(blocker / "sub"), framework_value=None)


def test_an_inherited_value_is_reported_as_inherited(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    with pytest.raises(CacheDirectoryError, match="INHERITED"):
        _create_cache_dir(
            "TRITON_CACHE_DIR", str(blocker / "sub"), framework_value=str(tmp_path / "own")
        )
