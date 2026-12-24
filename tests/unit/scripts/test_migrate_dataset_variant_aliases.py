"""The variant-alias fixer rewrites only the variant lines it owns."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = (
    Path(__file__).resolve().parents[3] / "scripts" / "ci" / "migrate_dataset_variant_aliases.py"
)
_spec = importlib.util.spec_from_file_location("migrate_dataset_variant_aliases", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


@pytest.mark.parametrize("alias,canon", sorted(mod.VARIANT_ALIASES.items()))
def test_each_alias_is_rewritten_in_place(alias: str, canon: str) -> None:
    text = f"a: 1  # keep\ndata:\n  datasets:\n    - name: x\n      variant: {alias}  # note\n"
    out, n = mod.migrate_text(text)
    assert n == 1
    assert out == text.replace(f"variant: {alias}", f"variant: {canon}")


def test_canonical_and_unrelated_variant_keys_untouched() -> None:
    text = "other:\n  variant: 2d\ndata:\n  datasets:\n    - variant: 2d_full\n"
    assert mod.migrate_text(text) == (text, 0)


def test_the_schema_refuses_every_alias_and_accepts_its_target() -> None:
    from spectramr.config.schemas.data import DatasetSourceSchema

    for alias, canon in mod.VARIANT_ALIASES.items():
        with pytest.raises(ValueError):
            DatasetSourceSchema(variant=alias)
        assert DatasetSourceSchema(variant=canon).variant == canon
