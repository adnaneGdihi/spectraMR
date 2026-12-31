"""``audit-pair`` exits 0 for a single-factor pair and 2 when another key differs."""

from pathlib import Path

import pytest

from spectramr.cli.app import build_parser

ARM = "metadata: {group: g}\ntraining: {seed: 1}\n"


@pytest.mark.parametrize(("seed", "code"), [("1", 0), ("2", 2)])
def test_exit_code_follows_the_diff(tmp_path: Path, seed: str, code: int) -> None:
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text(ARM)
    b.write_text(ARM.replace("seed: 1", f"seed: {seed}"))
    args = build_parser().parse_args(["audit-pair", str(a), str(b)])
    assert args.func(args) == code
