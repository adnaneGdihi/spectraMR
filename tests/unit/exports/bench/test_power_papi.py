"""Q8: the PAPI backend; absence of ``pypapi`` is a stated reason (the binding is unvalidated here)."""

import pytest

from spectramr.exports.bench import power_papi
from spectramr.exports.bench.power import get_power_backend

pytestmark = pytest.mark.unit


def test_without_pypapi_the_reason_names_the_package(monkeypatch) -> None:
    monkeypatch.setattr(power_papi, "HAVE_PYPAPI", False)
    backend = get_power_backend("papi")
    backend.start()
    assert backend.stop() is None and "pypapi" in backend.unavailable_reason
