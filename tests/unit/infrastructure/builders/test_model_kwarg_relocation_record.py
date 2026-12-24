"""``Relocation`` is a plain record; ``targets`` is the one formatter of its ``canonical``."""

from __future__ import annotations

from spectramr.infrastructure.builders.model_kwarg_relocation_record import (
    REST_KEY,
    Relocation,
    targets,
)


def test_targets_wraps_a_path_and_passes_a_tuple_through() -> None:
    assert targets(Relocation("model.in_channels", "ssot-copy", "d", "r")) == ("model.in_channels",)
    assert targets(Relocation(("a.type", "b.type"), "child", "d", "r", ("m",))) == (
        "a.type",
        "b.type",
    )


def test_a_record_binds_every_model_and_every_value_unless_it_says_otherwise() -> None:
    rec = Relocation("x", "moved", "d", "r")
    assert rec.models == () and rec.when == ""


def test_the_remainder_key_is_the_star() -> None:
    assert REST_KEY == "*"
