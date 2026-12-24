"""require_tkbn skips on the two known absences and re-raises every other import failure."""

import sys

import pytest

from tests.utils.tkbn_oracle import have_tkbn, require_tkbn


def _plant(monkeypatch, tmp_path, body: str) -> None:
    (tmp_path / "torchkbnufft.py").write_text(body)
    monkeypatch.delitem(sys.modules, "torchkbnufft", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))


@pytest.mark.parametrize(
    "body",
    [
        "import a_module_that_does_not_exist",
        "raise RuntimeError('cannot compile with torch.jit.script')",
        "raise RuntimeError('failed in _script_impl')",
    ],
)
def test_the_known_failures_skip(monkeypatch, tmp_path, body):
    _plant(monkeypatch, tmp_path, body)
    assert have_tkbn() is False
    with pytest.raises(pytest.skip.Exception):
        require_tkbn()


@pytest.mark.parametrize(
    ("body", "error"),
    [
        ("raise RuntimeError('CUDA driver mismatch')", RuntimeError),
        ("raise OSError('libtorch_cpu.so is corrupt')", OSError),
        ("raise ValueError('bad build')", ValueError),
    ],
)
def test_any_other_failure_is_not_silent(monkeypatch, tmp_path, body, error):
    _plant(monkeypatch, tmp_path, body)
    with pytest.raises(error):
        require_tkbn()
    with pytest.raises(error):
        have_tkbn()
