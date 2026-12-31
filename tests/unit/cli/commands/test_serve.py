"""``spectramr serve`` argument handling."""

from __future__ import annotations

import pytest

from spectramr.cli.app import build_parser


def test_defaults_are_loopback() -> None:
    args = build_parser().parse_args(["serve", "--reconstruction", "zero_filled"])
    assert args.host == "127.0.0.1" and args.port == 9002 and not args.allow_remote


@pytest.mark.parametrize(
    "argv",
    [
        ["serve"],
        ["serve", "--model", "a.pt", "--reconstruction", "zero_filled"],
        ["serve", "--reconstruction", "zero_filled", "--contrast", "T1"],
        ["serve", "--reconstruction", "zero_filled", "--readout-axis", "first"],
        ["serve", "--reconstruction", "zero_filled", "--readout-oversampling", "keep"],
    ],
)
def test_contradicting_arguments_exit_2(argv) -> None:
    args = build_parser().parse_args(argv)
    assert args.func(args) == 2
