"""The plain-audit witness for entry kwargs an inline strategy drops: planted per list and per shape."""

from __future__ import annotations

from types import SimpleNamespace
from typing import ClassVar

import pytest

from spectramr.infrastructure.validation.witness.checks import inline_entry_kwargs_check as chk


class _Inline:
    inline_losses: ClassVar[frozenset[str] | None] = frozenset({"l1"})
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset()


class _Routed(_Inline):
    routed_loss_kwargs: ClassVar[frozenset[str]] = frozenset({"l1"})


class _Undeclared:
    pass


def _entry(name="l1", kwargs=None, enabled=True):
    return SimpleNamespace(name=name, kwargs=kwargs or {}, enabled=enabled)


def _settings(**lists):
    return SimpleNamespace(losses=SimpleNamespace(**lists))


@pytest.mark.parametrize("list_name", chk._LISTS)
def test_an_inline_entry_with_kwargs_is_flagged_in_every_list(list_name):
    out = chk.entry_kwargs_defects(
        _settings(**{list_name: [_entry(kwargs={"reduction": "sum"})]}), _Inline
    )
    assert len(out) == 1 and list_name in out[0] and "inline" in out[0]


@pytest.mark.parametrize(
    ("entry", "cls"),
    [
        (_entry(kwargs={"reduction": "sum"}), _Routed),
        (_entry(), _Inline),
        (_entry(kwargs={"reduction": "sum"}, enabled=False), _Inline),
        (_entry(name="ssim", kwargs={"window": 7}), _Inline),
        (_entry(kwargs={"reduction": "sum"}), _Undeclared),
        (_entry(kwargs={"reduction": "sum"}), None),
    ],
    ids=["routed", "no-kwargs", "disabled", "not-inline", "undeclared", "unresolved"],
)
def test_routed_empty_disabled_foreign_and_unresolved_entries_pass(entry, cls):
    assert chk.entry_kwargs_defects(_settings(image_losses=[entry]), cls) == []


def test_the_witness_fails_with_the_entry_named(monkeypatch):
    monkeypatch.setattr(chk, "_resolve_strategy", lambda s: _Inline)
    subject = SimpleNamespace(settings=_settings(kspace_losses=[_entry(kwargs={"p": 1})]))
    verdict = chk.inline_entry_kwargs_are_routed(subject)
    assert not verdict.passed and "kspace_losses" in verdict.message


def test_the_witness_passes_when_nothing_is_dropped(monkeypatch):
    monkeypatch.setattr(chk, "_resolve_strategy", lambda s: _Routed)
    subject = SimpleNamespace(settings=_settings(image_losses=[_entry(kwargs={"p": 1})]))
    assert chk.inline_entry_kwargs_are_routed(subject).passed
