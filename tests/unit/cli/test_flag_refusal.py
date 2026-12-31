"""A flag set on a route that does not read it."""

from __future__ import annotations

from argparse import Namespace

import pytest

from spectramr.cli.adaptation_flags import ADAPTATION_FLAGS
from spectramr.cli.adapter_bank_flags import ADAPTER_BANK_FLAGS
from spectramr.cli.flag_refusal import refuse_flags


def test_only_a_set_flag_is_refused_and_named() -> None:
    names = (*ADAPTATION_FLAGS, *ADAPTER_BANK_FLAGS, "chain", "from_yaml")
    refuse_flags(Namespace(adapter_bank=None, from_yaml=False), "--test-split", names)
    given = Namespace(adapter_match=["field"], adapt_steps=0, from_yaml=True, other=1)
    with pytest.raises(SystemExit) as raised:
        refuse_flags(given, "--test-split", names)
    assert str(raised.value) == (
        "--adapt-steps, --adapter-match, --from-yaml is not read with --test-split; drop it"
    )
