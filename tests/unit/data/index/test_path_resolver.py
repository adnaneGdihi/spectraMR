"""Unit tests for the centralized path resolver.

Targets ``spectramr.data.index.path_resolver``:
- ``PathResolver.resolve`` handles relative, absolute, and empty paths.
- ``PathResolver.resolve`` joins relative paths with the project root.
- Legacy absolute-prefix stripping works when configured via env var.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Canary
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# PathResolver.resolve — empty / None / falsy inputs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("empty_path", ["", None])
def test_resolve_falsy_input_returns_as_is(empty_path) -> None:
    from spectramr.data.index.path_resolver import PathResolver

    result = PathResolver.resolve(empty_path)
    assert result == empty_path


# ---------------------------------------------------------------------------
# Relative path joins with project root
# ---------------------------------------------------------------------------


def test_resolve_relative_path_joins_project_root(monkeypatch) -> None:
    from spectramr.core.project_root import find_project_root
    from spectramr.data.index.path_resolver import PathResolver

    monkeypatch.delenv("PROJECT_ROOT", raising=False)
    monkeypatch.delenv("SPECTRAMR_DATA_ROOT", raising=False)

    relative = "some/nonexistent/file.h5"
    result = PathResolver.resolve(relative, must_exist=False)
    project_root = find_project_root()
    expected = str(project_root / relative)
    assert result == expected


def test_resolve_existing_relative_joins_project_root(monkeypatch) -> None:
    """A relative path is resolved against the project root, not returned as-is."""
    from spectramr.core.project_root import find_project_root
    from spectramr.data.index.path_resolver import PathResolver

    monkeypatch.delenv("PROJECT_ROOT", raising=False)
    monkeypatch.delenv("SPECTRAMR_DATA_ROOT", raising=False)

    result = PathResolver.resolve("pyproject.toml")
    assert result == str(find_project_root() / "pyproject.toml")


def test_project_root_env_var_wins_over_the_checkout(tmp_path, monkeypatch) -> None:
    from spectramr.data.index.path_resolver import PathResolver

    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.delenv("SPECTRAMR_DATA_ROOT", raising=False)
    assert PathResolver.resolve("a/b.h5", must_exist=False) == str(tmp_path.resolve() / "a/b.h5")
    (tmp_path / "pyproject.toml").touch()
    assert PathResolver.resolve("pyproject.toml") == str(tmp_path.resolve() / "pyproject.toml")


# ---------------------------------------------------------------------------
# Absolute path passthrough
# ---------------------------------------------------------------------------


def test_resolve_unknown_absolute_path_raises_unless_must_exist_false() -> None:
    from spectramr.data.index.path_resolver import PathResolver

    abs_path = "/tmp/__spectramr_test_nonexistent_9876__/file.h5"
    with pytest.raises(FileNotFoundError):
        PathResolver.resolve(abs_path)
    # A write destination opts in and gets the absolute path back unchanged.
    assert PathResolver.resolve(abs_path, must_exist=False) == abs_path


# ---------------------------------------------------------------------------
# PROJECT_ROOT env var override
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Legacy prefix stripping
# ---------------------------------------------------------------------------


def test_legacy_prefix_strips_and_joins(tmp_path, monkeypatch) -> None:
    """When SPECTRAMR_LEGACY_ABS_PREFIXES is set, matching absolutes are stripped."""
    import importlib

    monkeypatch.setenv("SPECTRAMR_LEGACY_ABS_PREFIXES", "/cluster/mount")
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    # We need to reimport with the patched env.
    import spectramr.data.index.path_resolver as pr_mod

    importlib.reload(pr_mod)
    try:
        # Create a real file in tmp_path to satisfy the "if joined.exists()" branch.
        target = tmp_path / "data" / "file.h5"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()

        result = pr_mod.PathResolver.resolve("/cluster/mount/data/file.h5")
        assert result == str(target)
    finally:
        importlib.reload(pr_mod)  # restore module state


# ---------------------------------------------------------------------------
# Edge: resolve called with only whitespace
# ---------------------------------------------------------------------------


def test_edge_whitespace_path_is_not_empty(tmp_path) -> None:
    """A whitespace string is not falsy in Python — it should go through the
    normal resolution path without crashing."""
    from spectramr.data.index.path_resolver import PathResolver

    with pytest.raises(FileNotFoundError):
        PathResolver.resolve("   ")
    assert isinstance(PathResolver.resolve("   ", must_exist=False), str)


# ---------------------------------------------------------------------------
# Resolution is root-relative: never CWD, never a silent passthrough
# ---------------------------------------------------------------------------


def test_relative_ignores_cwd(tmp_path, monkeypatch) -> None:
    """A same-named decoy under the start directory must not win."""
    from spectramr.data.index.path_resolver import PathResolver

    root = tmp_path / "root"
    target = root / "data" / "x.h5"
    target.parent.mkdir(parents=True)
    target.touch()
    decoy_dir = tmp_path / "elsewhere"
    (decoy_dir / "data").mkdir(parents=True)
    (decoy_dir / "data" / "x.h5").touch()

    monkeypatch.setenv("PROJECT_ROOT", str(root))
    monkeypatch.chdir(decoy_dir)
    assert PathResolver.resolve("data/x.h5") == str(target)


def test_missing_raises(tmp_path, monkeypatch) -> None:
    """A relative path absent from the root raises, and the message lists the candidate."""
    from spectramr.data.index.path_resolver import PathResolver

    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    with pytest.raises(FileNotFoundError) as excinfo:
        PathResolver.resolve("data/missing.h5")
    assert str(tmp_path / "data" / "missing.h5") in str(excinfo.value)


def test_missing_absolute_raises(tmp_path) -> None:
    from spectramr.data.index.path_resolver import PathResolver

    missing = tmp_path / "absent" / "file.h5"
    with pytest.raises(FileNotFoundError) as excinfo:
        PathResolver.resolve(str(missing))
    assert str(missing) in str(excinfo.value)


def test_must_exist_false_allows_destination(tmp_path, monkeypatch) -> None:
    """A write destination that does not exist yet resolves under the root when opted in."""
    from spectramr.data.index.path_resolver import PathResolver

    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    assert PathResolver.resolve("out/new.h5", must_exist=False) == str(tmp_path / "out" / "new.h5")


def test_repo_relative_path_resolves_when_data_root_names_the_data_dir(
    tmp_path, monkeypatch
) -> None:
    """The documented ``.env`` sets SPECTRAMR_DATA_ROOT=./databases; ``databases/...`` must still resolve."""
    import spectramr.data.index.path_resolver as pr

    repo = tmp_path / "repo"
    target = repo / "databases" / "m4raw" / "a.h5"
    target.parent.mkdir(parents=True)
    target.touch()
    monkeypatch.delenv("PROJECT_ROOT", raising=False)
    monkeypatch.setenv("SPECTRAMR_DATA_ROOT", "./databases")
    monkeypatch.setattr(pr, "find_project_root", lambda: repo)
    monkeypatch.chdir(repo)
    assert pr.PathResolver.resolve("databases/m4raw/a.h5") == str(target)


def test_data_root_relative_path_still_resolves(tmp_path, monkeypatch) -> None:
    """A path written relative to the data directory resolves through SPECTRAMR_DATA_ROOT."""
    import spectramr.data.index.path_resolver as pr

    data = tmp_path / "data"
    target = data / "m4raw" / "a.h5"
    target.parent.mkdir(parents=True)
    target.touch()
    monkeypatch.delenv("PROJECT_ROOT", raising=False)
    monkeypatch.setenv("SPECTRAMR_DATA_ROOT", str(data))
    monkeypatch.setattr(pr, "find_project_root", lambda: tmp_path / "repo")
    assert pr.PathResolver.resolve("m4raw/a.h5") == str(target)


def test_relative_env_root_is_made_absolute(tmp_path, monkeypatch) -> None:
    """Every candidate is absolute, so the result does not depend on a later chdir."""
    import spectramr.data.index.path_resolver as pr

    (tmp_path / "databases").mkdir()
    (tmp_path / "databases" / "f.h5").touch()
    monkeypatch.delenv("PROJECT_ROOT", raising=False)
    monkeypatch.setenv("SPECTRAMR_DATA_ROOT", "./databases")
    monkeypatch.setattr(pr, "find_project_root", lambda: tmp_path / "nowhere")
    monkeypatch.chdir(tmp_path)
    assert Path(pr.PathResolver.resolve("f.h5")).is_absolute()
