"""SPEC-LIFECYCLE-001 I9: ``spectramr model-card`` prints the card a tiny CPU run's manifest supports."""

import json

from spectramr.cli.app import build_parser
from tests.fixtures.tiny_cpu_run import run_tiny


def test_model_card_verb_on_a_tiny_run_checkpoint(tmp_path, capsys) -> None:
    run_tiny(tmp_path / "run", iterations=3)
    out = tmp_path / "card"
    args = build_parser().parse_args(
        ["model-card", str(tmp_path / "run"), "--select", "latest", "--out", str(out)]
    )
    assert args.func(args) == 0
    text = capsys.readouterr().out
    assert (
        "## Provenance: run" in text
        and "## Provenance: calibration\n- **status**: declared-none" in text
    )
    assert (
        json.loads((out / "model_card.json").read_text())["additional_info"]["provenance"]["run"][
            "seed"
        ]
        == 0
    )
