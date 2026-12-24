"""The reverse-physics value sets and key map are consistent with each other."""

from spectramr.models.diffusion.reverse_physics_constants import (
    DECAY_ENVELOPE_SHAPES,
    HOOKED_REVERSE_MODES,
    REVERSE_PHYSICS_KEYS,
    SUPPORT_ORDERED_REVERSE_MODE,
    VALID_DECAY_ENVELOPES,
)


def test_valid_envelopes_are_off_plus_the_shape_table() -> None:
    assert {"off", *DECAY_ENVELOPE_SHAPES} == VALID_DECAY_ENVELOPES


def test_support_ordered_mode_is_hooked_and_every_key_is_prefixed() -> None:
    assert SUPPORT_ORDERED_REVERSE_MODE in HOOKED_REVERSE_MODES
    assert all(v.startswith("reverse_") for v in REVERSE_PHYSICS_KEYS.values())
