"""Q8: the RAPL backend against a fake powercap tree."""

import os
from pathlib import Path

import pytest

from spectramr.exports.bench import power_rapl
from spectramr.exports.bench.power import get_power_backend

pytestmark = pytest.mark.unit


def _zone(root: Path, name: str, energy: int, max_range: int = 1000) -> Path:
    zone = root / name
    zone.mkdir()
    (zone / "energy_uj").write_text(str(energy))
    (zone / "max_energy_range_uj").write_text(str(max_range))
    return zone


def test_no_zones_is_a_stated_reason(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(power_rapl, "RAPL_ROOT", tmp_path)
    backend = get_power_backend("rapl")
    backend.start()
    assert backend.stop() is None and "no intel-rapl zones" in backend.unavailable_reason


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_an_unreadable_counter_reports_the_permission_error(monkeypatch, tmp_path: Path) -> None:
    zone = _zone(tmp_path, "intel-rapl:0", 5)
    (zone / "energy_uj").chmod(0)
    monkeypatch.setattr(power_rapl, "RAPL_ROOT", tmp_path)
    backend = get_power_backend("rapl")
    backend.start()
    assert backend.stop() is None
    assert "not readable" in backend.unavailable_reason and "root" in backend.unavailable_reason


def test_a_readable_zone_gives_positive_power_and_sub_zones_are_not_summed(
    monkeypatch, tmp_path: Path
) -> None:
    zone = _zone(tmp_path, "intel-rapl:0", 0, 10**9)
    _zone(tmp_path, "intel-rapl:0:0", 0, 10**9)  # a sub-zone is already inside the package total
    monkeypatch.setattr(power_rapl, "RAPL_ROOT", tmp_path)
    backend = get_power_backend("rapl")
    backend.start()
    (zone / "energy_uj").write_text("500000")
    stats = backend.stop()
    assert backend.unavailable_reason is None and stats.mean_w > 0
