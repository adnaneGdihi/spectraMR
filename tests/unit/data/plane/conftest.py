"""Binds each plane test to its tape of frozen-twin outcomes (``_frozen_twin``), so a twin
called inside a test function replays per test, not from the module tape."""

from __future__ import annotations

import functools
import itertools
import shutil
import tempfile
from pathlib import Path

import pytest

from tests.unit.data.plane import _frozen_twin, _twin_codec


@functools.cache
def _calls_a_twin(path: str) -> bool:
    return "twin(__name__" in Path(path).read_text()


@pytest.fixture(autouse=True)
def _twin_tape(request):
    if not _calls_a_twin(request.module.__file__):
        yield
        return
    tmp_path = request.getfixturevalue("tmp_path")
    basetemp = request.config._tmp_path_factory.getbasetemp()
    # tempfile directories get counted names in a fresh local directory, so a path a twin
    # returns matches the tape once substituted; local, because a reader that
    # still holds a file open leaves an NFS directory undeletable.
    tempdir = Path(tempfile.mkdtemp(prefix="spectramr-twin-"))
    _twin_codec.BASETEMP[:] = [str(tmp_path), str(tempdir), str(basetemp)]
    names = (f"tmp{i:04d}" for i in itertools.count())
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(tempfile, "tempdir", str(tempdir))
        mp.setattr(tempfile, "_get_candidate_names", lambda: names)
        _frozen_twin.begin(request.module.__file__, request.node.nodeid)
        try:
            yield
        finally:
            _frozen_twin.end()
            shutil.rmtree(tempdir, ignore_errors=True)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    # A skip inside the test stops its twin calls as a failure does.
    stopped = report.failed or report.skipped
    if call.when == "call" and stopped and _calls_a_twin(item.module.__file__):
        _frozen_twin.abandon()
