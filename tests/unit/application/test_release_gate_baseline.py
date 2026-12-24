"""Characterization (SPEC-LIFECYCLE-001 X9): the ``Row``/``Status`` shape the release rows reuse."""

import dataclasses

import pytest

from spectramr.application.verify_run_checks import Row, Status


# SPEC-LIFECYCLE-001 X9: SKIP added on purpose (absent report / null field is shown, not failed).
def test_status_has_exactly_five_values() -> None:
    assert [s.value for s in Status] == ["pass", "fail", "unverified", "info", "skip"]


def test_row_is_a_frozen_seven_field_record_with_optional_reason() -> None:
    names = [f.name for f in dataclasses.fields(Row)]
    assert names == ["check", "subject", "declared", "observed", "status", "source", "reason"]
    row = Row("c", "s", 1, 1, Status.PASS, "src")
    assert row.reason is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.check = "other"  # type: ignore[misc]


def test_verify_run_does_not_block_on_an_unverified_row() -> None:
    """``verify_run.py:254-258``: exit 1 only for FAIL; UNVERIFIED is counted, not blocking.

    The release gate must differ (UNVERIFIED blocks); ``test_verify_run.py:82-85`` pins the
    exit-0 behaviour of the existing consumer end to end.
    """
    import inspect

    from spectramr.application import verify_run

    src = inspect.getsource(verify_run)
    assert "failed = [r for r in rows if r.status is Status.FAIL]" in src
    assert "exit_code = 1 if failed else 2 if" in src
