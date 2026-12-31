"""``spectramr view``."""

from __future__ import annotations

from spectramr.cli.app import build_parser


def test_a_missing_volume_exits_2(tmp_path) -> None:
    args = build_parser().parse_args(["view", str(tmp_path / "absent.nii.gz")])
    assert args.func(args) == 2
