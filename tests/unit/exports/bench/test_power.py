"""Q8: the power-backend registry (green) and the unknown-name refusal (strict xfail)."""

import subprocess
import sys

import pytest

from spectramr.domain.exceptions import ConfigurationError
from spectramr.exports.bench import power
from spectramr.exports.bench.power import POWER_BACKENDS, get_power_backend, register_power_backend

pytestmark = pytest.mark.unit


def _cold(code: str) -> str:
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    return out.stdout.strip().splitlines()[-1]


def test_the_registry_module_alone_registers_no_backend() -> None:
    code = (
        "import sys, spectramr.exports.bench.power as p;"
        "print(sorted(p.POWER_BACKENDS), 'spectramr.exports.bench.power_proto' in sys.modules)"
    )
    assert _cold(code) == "[] False"


def test_importing_the_package_imports_no_submodule() -> None:
    code = (
        "import sys, spectramr.exports.bench;"
        "print(any(m.startswith('spectramr.exports.bench.') for m in sys.modules))"
    )
    assert _cold(code) == "False"


def test_the_decorator_records_the_class_under_its_name() -> None:
    @register_power_backend("scratch_test_backend")
    class _Scratch:
        pass

    try:
        assert POWER_BACKENDS["scratch_test_backend"] is _Scratch
    finally:
        POWER_BACKENDS.pop("scratch_test_backend")


def test_every_backend_registers_when_the_registry_is_asked_for_one() -> None:
    get_power_backend("fake")
    assert {"tegrastats", "nvml", "fake", "rapl", "papi"} <= set(power.POWER_BACKENDS)


def test_an_unknown_power_backend_raises() -> None:
    with pytest.raises(ConfigurationError):
        get_power_backend("no_such_backend")
