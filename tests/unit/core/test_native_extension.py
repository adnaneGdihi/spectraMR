"""The one guarded import of ``spectramr_io`` and the selectors that read it."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

from spectramr.core import native_extension
from spectramr.data.readers import native as native_readers
from spectramr.infrastructure.physics.sampling.mask_generator import poisson_backend

_SELECTORS = [
    "spectramr.infrastructure.physics.sampling.mask_generator.poisson_backend",
    "spectramr.data.readers.reader_backend",
]


def test_the_message_names_the_variable_the_value_and_the_build_command() -> None:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(native_extension, "spectramr_io", None)
        with pytest.raises(ImportError) as err:
            native_extension.native_module("SOME_VAR", "native")
    assert str(err.value) == (
        "SOME_VAR=native but spectramr_io is not importable; build it with "
        "`pip install spectramr-io` or unset SOME_VAR"
    )


def test_every_accessor_reads_the_owner_at_call_time(monkeypatch) -> None:
    fake = SimpleNamespace()
    monkeypatch.setattr(native_extension, "spectramr_io", fake)
    assert poisson_backend.native() is fake
    assert native_readers._native() is fake
    monkeypatch.setattr(native_extension, "spectramr_io", None)
    for accessor, var in (
        (poisson_backend.native, "the Poisson-disc masks"),
        (native_readers._native, "the file readers"),
    ):
        with pytest.raises(ImportError, match=var):
            accessor()


def test_no_selector_imports_the_extension_itself() -> None:
    import importlib

    for name in _SELECTORS:
        module = importlib.import_module(name)
        assert "spectramr_io" not in vars(module), name


def test_an_absent_extension_raises_at_import_and_names_the_install_command() -> None:
    code = "import sys; sys.modules['spectramr_io'] = None\nfrom spectramr.core import native_extension"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode != 0
    assert "required dependency" in done.stderr and "pip install spectramr-io" in done.stderr


def test_extension_for_names_its_user_and_every_missing_symbol(monkeypatch) -> None:
    monkeypatch.setattr(native_extension, "spectramr_io", None)
    with pytest.raises(ImportError, match=r"^the plane has no fallback but .* not importable"):
        native_extension.extension_for("the plane has no fallback")
    fake = SimpleNamespace(a=1)
    monkeypatch.setattr(native_extension, "spectramr_io", fake)
    assert native_extension.extension_for("x", ["a"]) is fake
    with pytest.raises(ImportError, match=r"lacks \['b', 'c'\].*pip install spectramr-io`$"):
        native_extension.extension_for("x", ["c", "a", "b"])


def test_extension_submodule_returns_the_submodule_and_validates_symbols() -> None:
    import spectramr_io

    window = native_extension.extension_submodule("x", "window", ["plan"])
    assert window.__name__ == f"{spectramr_io.__name__}.window"
    with pytest.raises(ImportError, match=r"lacks \['nope'\]"):
        native_extension.extension_submodule("x", "window", ["nope"])


def _stub_package(tmp_path, monkeypatch, top: str, sub: str):
    import importlib
    import sys

    pkg = tmp_path / "stub_io"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(top)
    (pkg / "gpu.py").write_text(sub)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(native_extension, "spectramr_io", importlib.import_module("stub_io"))
    for name in [n for n in sys.modules if n.startswith("stub_io")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(native_extension, "spectramr_io", importlib.import_module("stub_io"))


def test_extension_submodule_checks_symbols_on_the_submodule(tmp_path, monkeypatch) -> None:
    _stub_package(tmp_path, monkeypatch, top="", sub="degrade = 1\n")
    assert native_extension.extension_submodule("x", "gpu", ["degrade"]).degrade == 1


def test_extension_submodule_raises_when_only_the_top_level_has_the_symbol(
    tmp_path, monkeypatch
) -> None:
    _stub_package(tmp_path, monkeypatch, top="degrade = 1\n", sub="other = 1\n")
    with pytest.raises(ImportError, match=r"stub_io\.gpu.*lacks \['degrade'\]"):
        native_extension.extension_submodule("x", "gpu", ["degrade"])


def test_extension_submodule_names_a_missing_submodule() -> None:
    with pytest.raises(ImportError, match=r"lacks the 'no_such_submodule' submodule.*pip install"):
        native_extension.extension_submodule("the stitch", "no_such_submodule")


def test_extension_submodule_reads_the_owner_at_call_time(monkeypatch) -> None:
    monkeypatch.setattr(native_extension, "spectramr_io", None)
    with pytest.raises(ImportError, match=r"^the stitch but .* not importable"):
        native_extension.extension_submodule("the stitch", "window")


def test_the_plane_spec_check_asks_the_one_guarded_import(monkeypatch) -> None:
    from spectramr.data.plane_spec import validate

    monkeypatch.setattr(native_extension, "spectramr_io", None)
    with pytest.raises(
        ImportError, match=r"plane spec check is Rust's \(plane_spec_check\) but spectramr_io"
    ):
        validate.plane_table()


def test_the_rust_quantile_ranks_as_the_installed_torch() -> None:
    from spectramr.core.quantile import _torch_ranks_in_input_dtype

    native = pytest.importorskip("spectramr_io")
    assert native.quantile_rank_rule() is _torch_ranks_in_input_dtype()


def test_op_is_the_dispatch_entry_point_and_names_its_user(monkeypatch) -> None:
    import spectramr_io.dispatch as dispatch

    bound = native_extension.op("x")
    monkeypatch.setattr(dispatch, "op", lambda *a, **k: ("patched", a, k))
    assert bound("n", 1, k=2) == ("patched", ("n", 1), {"k": 2})
    monkeypatch.setattr(native_extension, "spectramr_io", None)
    with pytest.raises(ImportError, match=r"^the flip runs but spectramr_io is not importable"):
        native_extension.op("the flip runs")


def test_op_raises_when_the_build_lacks_the_entry_point(monkeypatch) -> None:
    import importlib

    fake = SimpleNamespace(__name__="spectramr_io")
    monkeypatch.setattr(native_extension, "spectramr_io", fake)
    monkeypatch.setattr(importlib, "import_module", lambda name: SimpleNamespace())
    with pytest.raises(ImportError, match=r"^the flip runs but .* lacks \['op'\]"):
        native_extension.op("the flip runs")
