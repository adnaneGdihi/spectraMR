"""Q8: the NVML backend; absence of ``pynvml`` is a stated reason."""

import pytest

from spectramr.exports.bench import power_nvml
from spectramr.exports.bench.power import get_power_backend

pytestmark = pytest.mark.unit


def test_without_pynvml_the_reason_names_the_package(monkeypatch) -> None:
    monkeypatch.setattr(power_nvml, "HAVE_PYNVML", False)
    backend = get_power_backend("nvml")
    backend.start()
    assert backend.stop() is None and "pynvml" in backend.unavailable_reason


def test_a_driver_that_cannot_init_nvml_is_a_reason(monkeypatch) -> None:
    class NvmlTestError(Exception):
        pass

    class Fake:
        NVMLError = NvmlTestError

        @staticmethod
        def nvmlInit() -> None:  # noqa: N802
            raise NvmlTestError("Driver Not Loaded")

    monkeypatch.setattr(power_nvml, "pynvml", Fake)
    monkeypatch.setattr(power_nvml, "HAVE_PYNVML", True)
    backend = get_power_backend("nvml")
    backend.start()
    assert backend.stop() is None and "Driver Not Loaded" in backend.unavailable_reason
