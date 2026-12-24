"""SPEC-LIFECYCLE-001 F11: ``AdapterBank`` selection; a wrong or missing adapter must raise."""

import subprocess
import sys
from pathlib import Path

import pytest

from spectramr.config.schemas.adapter_bank import AdapterBankConfig, AdapterKey
from spectramr.infrastructure.inference.adapter_bank import (
    AdapterBank,
    AdapterMismatchError,
    AdapterSelectionStamp,
)
from tests.fixtures.adapter_bank_files import write_bank_adapter

pytestmark = pytest.mark.unit

F11 = "SPEC-LIFECYCLE-001 F11"


def _bank(override=None, entries=None):
    cfg = AdapterBankConfig(path="bank", match_on=["field"], override=override)
    entries = entries or ((Path("bank/t3.pt"), AdapterKey(field_strength_t=3.0)),)
    return AdapterBank(cfg, tuple(entries))


# --- green: declarations --------------------------------------------------------------------


def test_the_error_is_a_value_error_and_the_stamp_shape():
    assert issubclass(AdapterMismatchError, ValueError)
    assert set(AdapterSelectionStamp.__annotations__) == {"adapter", "matched_on", "override"}


def test_the_bank_is_a_frozen_value():
    with pytest.raises(AttributeError):
        _bank().entries = ()


def test_the_bank_is_not_imported_by_the_inference_package_but_resolves_cold():
    # Changed on purpose: it pinned "unreachable"; now the kind registry is reachable by import.
    code = (
        "import sys, spectramr.infrastructure.inference as p;"
        "print('spectramr.infrastructure.inference.adapter_bank' in sys.modules);"
        "import spectramr.infrastructure.inference.adapter_kinds as k;"
        "print(sorted(k.ADAPTER_KINDS))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip().splitlines()[-2:] == ["False", "['lora']"]


def test_the_production_route_is_infer_not_load_checkpoint():
    import inspect

    from spectramr.pipelines import infer

    assert "AdapterSwitcher" in inspect.getsource(infer._batch_predictor)


# --- plants (F11 flipped) -------------------------------------------------------------------


def test_a_1p5t_scan_against_a_3t_keyed_bank_raises_naming_the_metadata_and_adapters():
    with pytest.raises(AdapterMismatchError, match=r"field=1\.5.*t3\.pt: field=3\.0"):
        _bank().select({"field_strength": 1.5})


def test_a_scan_with_no_field_strength_raises_naming_the_axis():
    with pytest.raises(AdapterMismatchError, match=r"no 'field' group label.*t3\.pt"):
        _bank().select({})


def test_a_matching_scan_selects_its_adapter():
    assert _bank().select({"field_strength": 3.0}) == Path("bank/t3.pt")


def _write_pair(root, keys):
    for i, key in enumerate(keys):
        write_bank_adapter(root / f"a{i}.pt", key, seed=i)


def test_a_bank_with_two_entries_for_one_key_raises(tmp_path):
    # Strengthened: the prototype plant used an empty directory, which raises for another reason.
    _write_pair(tmp_path, [AdapterKey(field_strength_t=3.0), AdapterKey(field_strength_t=3.0)])
    with pytest.raises(AdapterMismatchError, match=r"a0\.pt and a1\.pt are both keyed"):
        AdapterBank.build(AdapterBankConfig(path=str(tmp_path), match_on=["field"]))


def test_an_empty_bank_raises(tmp_path):
    with pytest.raises(AdapterMismatchError, match="holds no"):
        AdapterBank.build(AdapterBankConfig(path=str(tmp_path), match_on=["field"]))


def test_a_built_bank_selects_by_key(tmp_path):
    _write_pair(tmp_path, [AdapterKey(field_strength_t=1.5), AdapterKey(field_strength_t=3.0)])
    bank = AdapterBank.build(AdapterBankConfig(path=str(tmp_path), match_on=["field"]))
    assert bank.select({"field_strength": 3.0}).name == "a1.pt"
    assert bank.select({"field_strength": 1.5}).name == "a0.pt"


def test_a_scan_matching_two_wildcard_adapters_is_refused():
    wild = ((Path("b/x.pt"), AdapterKey()), (Path("b/y.pt"), AdapterKey(field_strength_t=3.0)))
    with pytest.raises(AdapterMismatchError, match="matches 2 adapters"):
        _bank(entries=wild).select({"field_strength": 3.0})


def test_an_override_naming_no_entry_raises():
    with pytest.raises(AdapterMismatchError, match=r"names no entry.*t3\.pt"):
        _bank(override="nope.pt").select({"field_strength": 3.0})


def test_an_override_selects_without_a_match():
    assert _bank(override="t3.pt").select({"field_strength": 1.5}) == Path("bank/t3.pt")


def test_an_override_is_recorded_in_the_stamp():
    stamp = _bank(override="bank/t3.pt").stamp({"field_strength": 1.5})
    assert stamp["override"] == "bank/t3.pt" and stamp["adapter"] == "bank/t3.pt"


def test_a_stamp_without_override_records_none():
    stamp = _bank().stamp({"field_strength": 3.0})
    assert stamp["override"] is None and stamp["matched_on"] == ["field=3.0"]
