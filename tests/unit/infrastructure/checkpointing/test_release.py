"""SPEC-LIFECYCLE-001 C1: the released-part resolver."""

import inspect
import subprocess
import sys
import typing

import pytest

from spectramr.infrastructure.checkpointing import payload, release

_LEGACY_META = {"schema_version": 1}  # a file with no manifest
_CONSOLIDATED_META = {"manifest": {"lifecycle": {"released_part": "ema"}}}


def test_release_part_source_declares_the_three_spellings() -> None:
    assert typing.get_args(release.ReleasePartSource) == (
        "consolidated",
        "override",
        "legacy_default",
    )


def test_released_part_signature() -> None:
    sig = inspect.signature(release.released_part)
    assert list(sig.parameters) == ["meta", "parts", "use_ema_override"]
    assert sig.parameters["use_ema_override"].kind is inspect.Parameter.KEYWORD_ONLY


def test_ops_is_a_part_since_schema_2() -> None:
    assert "ops" in payload.PARTS


def test_release_is_not_imported_by_the_package_or_a_bare_checkpointing_import() -> None:
    code = (
        "import sys, spectramr.infrastructure.checkpointing as c;"
        "print('spectramr.infrastructure.checkpointing.release' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_a_consolidation_record_wins() -> None:
    part = release.released_part(
        _CONSOLIDATED_META, ("meta", "models", "ema"), use_ema_override=None
    )
    assert part == ("ema", "consolidated")


def test_an_explicit_use_ema_is_an_override() -> None:
    part = release.released_part(_LEGACY_META, ("meta", "models", "ema"), use_ema_override=False)
    assert part == ("generator", "override")


def test_no_manifest_keeps_todays_default_and_says_so() -> None:
    with_ema = release.released_part(_LEGACY_META, ("meta", "models", "ema"), use_ema_override=None)
    without = release.released_part(_LEGACY_META, ("meta", "models"), use_ema_override=None)
    assert with_ema == ("ema", "legacy_default")
    assert without == ("generator", "legacy_default")


def test_an_unknown_part_raises() -> None:
    meta = {"manifest": {"lifecycle": {"released_part": "bogus"}}}
    with pytest.raises(ValueError, match="bogus"):
        release.released_part(meta, ("meta", "models"), use_ema_override=None)


def test_an_override_that_contradicts_the_recorded_consolidation_raises() -> None:
    with pytest.raises(ValueError, match="released"):
        release.released_part(_CONSOLIDATED_META, ("meta", "models", "ema"), use_ema_override=False)


def test_a_recorded_ema_without_an_ema_part_raises() -> None:
    with pytest.raises(ValueError, match="ema"):
        release.released_part(_CONSOLIDATED_META, ("meta", "models"), use_ema_override=None)
