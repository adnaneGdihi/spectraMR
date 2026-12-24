"""Q8/G13: the capability probe reports every field with a stated reason when unknown or denied."""

import pytest
from pydantic import ValidationError

from spectramr.exports.bench import capability
from spectramr.exports.bench.capability import Finding, probe_capabilities

from ._fake_papi import binding

pytestmark = pytest.mark.unit


@pytest.fixture
def host(tmp_path, monkeypatch):
    monkeypatch.setattr(capability, "SELINUX_ENFORCE", tmp_path / "enforce")
    monkeypatch.setattr(capability, "PERF_PARANOID", tmp_path / "paranoid")
    monkeypatch.setattr(capability.shutil, "which", lambda name: None)
    return tmp_path


@pytest.mark.parametrize(("raw", "mode"), [("1", "enforcing"), ("0", "permissive")])
def test_selinux_mode_is_read_from_selinuxfs(host, raw, mode) -> None:
    (host / "enforce").write_text(raw)
    assert probe_capabilities(None, ()).selinux_mode == Finding(value=mode, reason=None)


def test_selinux_absent_is_a_state_with_a_reason(host) -> None:
    found = probe_capabilities(None, ()).selinux_mode
    assert found.value == "absent" and "getenforce" in found.reason


def test_selinux_unreadable_is_unknown_with_the_os_error(host) -> None:
    (host / "enforce").mkdir()  # reading a directory raises OSError
    found = probe_capabilities(None, ()).selinux_mode
    assert found.value == "unknown" and "unreadable" in found.reason


def test_paranoid_level_and_its_absence(host) -> None:
    assert probe_capabilities(None, ()).perf_event_paranoid.value is None
    (host / "paranoid").write_text("2\n")
    assert probe_capabilities(None, ()).perf_event_paranoid == Finding(value=2, reason=None)


def test_no_pypapi_marks_every_event_unavailable_with_the_reason(host) -> None:
    probe = probe_capabilities(None, ("PAPI_TOT_INS",))
    assert probe.papi.value is False and "pypapi" in probe.papi.reason
    assert "pypapi" in probe.papi_events["PAPI_TOT_INS"].reason


def test_papi_version_counters_and_event_availability(host) -> None:
    probe = probe_capabilities(binding(missing={"PAPI_FP_OPS"}), ("PAPI_TOT_INS", "PAPI_FP_OPS"))
    assert probe.papi.value is True and probe.papi_version.value == "7.1.0"
    assert probe.num_hw_counters.value == 4
    assert probe.papi_events["PAPI_TOT_INS"].value is True
    assert probe.papi_events["PAPI_FP_OPS"].value is False
    assert "does not exist" in probe.papi_events["PAPI_FP_OPS"].reason


def test_an_selinux_denial_at_init_carries_the_denial_text_and_the_policy_hint(host) -> None:
    (host / "enforce").write_text("1")
    probe = probe_capabilities(binding(init_error=PermissionError("Permission denied")), ("E",))
    assert probe.papi.value is False
    assert "Permission denied" in probe.papi.reason and "ausearch" in probe.papi.reason
    assert probe.num_hw_counters.value is None and probe.num_hw_counters.reason


def test_a_null_or_false_finding_without_a_reason_is_rejected() -> None:
    for value in (None, False):
        with pytest.raises(ValidationError):
            Finding(value=value, reason=None)
