"""What the config hands to the writers of the sequences."""

from spectramr.data.plane.datasets._scanner_twin_sequences import write_spin_echo
from tests.unit.data.plane.datasets._twin_items import twin_config


def test_a_spin_echo_has_pulses_of_the_length_asked_for():
    row = {"family": "spin_echo", "tr_ms": 500, "te_ms": 20}
    found = []
    for more in ({}, {"pulse_ms": 2.0}):
        config = twin_config("brain/healthy", protocols={"p": row | more})
        text, _ = write_spin_echo(config, "brain", "p", 5.0, [15, 16], 32)
        found.append(text)
    assert found[0] != found[1]
