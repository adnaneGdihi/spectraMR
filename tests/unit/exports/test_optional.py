"""Rule-18 flags: one ``try`` per package, so one missing package never disables another."""

import importlib
import importlib.util
import logging
import sys
import types

import pytest

from spectramr.exports import _optional

pytestmark = pytest.mark.unit

_FLAGS = {
    "onnx": "HAVE_ONNX",
    "onnxscript": "HAVE_ONNXSCRIPT",
    "onnxruntime": "HAVE_ORT",
    "tensorrt": "HAVE_TENSORRT",
    "modelopt": "HAVE_MODELOPT",
}


@pytest.fixture
def reload_flags(monkeypatch):
    def run(missing: str) -> types.ModuleType:
        for pkg in _FLAGS:
            monkeypatch.setitem(sys.modules, pkg, None if pkg == missing else types.ModuleType(pkg))
        return importlib.reload(_optional)

    yield run
    monkeypatch.undo()
    importlib.reload(_optional)


def test_flags_report_the_real_state_of_this_environment() -> None:
    for pkg, flag in _FLAGS.items():
        assert getattr(_optional, flag) is (importlib.util.find_spec(pkg) is not None), pkg


@pytest.mark.parametrize("missing", sorted(_FLAGS))
def test_one_missing_package_disables_only_its_own_flag(missing, reload_flags, caplog) -> None:
    with caplog.at_level(logging.WARNING, logger=_optional.logger.name):
        mod = reload_flags(missing)
    assert {flag: getattr(mod, flag) for flag in _FLAGS.values()} == {
        flag: pkg != missing for pkg, flag in _FLAGS.items()
    }
    warned = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 1 and warned[0].startswith(f"{missing} is not installed")
