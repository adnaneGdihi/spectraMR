"""``inference_flag_kwargs``: the flags ``infer`` and ``predict`` forward."""

import argparse

from spectramr.cli.inference_dispatch import inference_flag_kwargs


def test_absent_flags_default():
    flags = inference_flag_kwargs(argparse.Namespace())
    assert flags.pop("from_yaml") is False
    assert set(flags.values()) == {None}


def test_given_flags_are_forwarded():
    args = argparse.Namespace(from_yaml=True, reverse_mode="additive", pe_gap_rule="r")
    flags = inference_flag_kwargs(args)
    assert (flags["from_yaml"], flags["reverse_mode"], flags["pe_gap_rule"]) == (
        True,
        "additive",
        "r",
    )
