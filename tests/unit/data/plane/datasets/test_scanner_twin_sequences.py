"""Sequences written ahead equal the ones written in place."""

import pytest

from spectramr.config.schemas.data.scanner_twin import ScannerTwinConfigSchema


def test_a_sequence_written_ahead_is_the_one_written_in_place():
    pytest.importorskip("spectramr_io.patient_twin")
    from spectramr.data.plane.datasets._scanner_twin_item import TwinScanner
    from spectramr.data.plane.datasets._scanner_twin_sequences import (
        prepare_sequences,
        write_spin_echo,
    )

    scanner = TwinScanner(
        ScannerTwinConfigSchema(
            matrix=64,
            patients=["brain/tumour"],
            protocols={"t1w": {"tr_ms": 500, "te_ms": 15}},
            protocol_of={"brain": ["t1w"]},
        )
    )
    lines = list(range(0, 64, 4))
    prepare_sequences(scanner, "brain", [("t1w", 0, lines)], 5.0, "nominal")
    # That of the scan and, because the scanner holds none yet, that of its target.
    assert [key[3] for key in scanner.ahead] == [tuple(lines), tuple(range(64))]
    text, seq = scanner.sequence("brain", "t1w", 5.0, lines)
    full = scanner.full_sequence("brain", "t1w", 5.0)
    assert not scanner.ahead
    assert full[0] == write_spin_echo(scanner.config, "brain", "t1w", 5.0, range(64), 64)[0]
    prepare_sequences(scanner, "brain", [("t1w", 0, lines)], 5.0, "nominal")
    assert [key[3] for key in scanner.ahead] == [tuple(lines)]
    assert text == write_spin_echo(scanner.config, "brain", "t1w", 5.0, lines, 64)[0]
    assert seq.md5 == scanner.sequence("brain", "t1w", 5.0, lines)[1].md5


def test_the_written_sequence_holds_the_dummies_and_the_lines_asked_for():
    pytest.importorskip("spectramr_io.patient_twin")
    from spectramr.data.plane.datasets._scanner_twin_sequences import DUMMIES, write_spin_echo

    config = ScannerTwinConfigSchema(
        matrix=64,
        patients=["brain/tumour"],
        protocols={"t1w": {"tr_ms": 500, "te_ms": 15}},
        protocol_of={"brain": ["t1w"]},
    )
    text, seq = write_spin_echo(config, "brain", "t1w", 5.0, [0, 32], 64)
    assert text == write_spin_echo(config, "brain", "t1w", 5.0, (0, 32), 64)[0]
    assert len(seq.timeline()) == 2 and DUMMIES == 8
