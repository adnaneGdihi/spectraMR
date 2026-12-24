"""Every test starts and ends without a stager; ``native`` stands in for the extension."""

from __future__ import annotations

import pytest

from spectramr.data.staging import background, clear_recorded_reports, copier
from tests.unit.data.staging._fakes import FakeNative


@pytest.fixture(autouse=True)
def _one_run():
    clear_recorded_reports()
    yield
    background.close()
    clear_recorded_reports()


@pytest.fixture
def native(monkeypatch) -> FakeNative:
    fake = FakeNative()
    monkeypatch.setattr(copier, "_native", lambda: fake)
    monkeypatch.setattr(copier, "COPY_THREADS", 1)  # so the copy order is the queue's
    return fake
