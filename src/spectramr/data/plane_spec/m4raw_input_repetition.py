"""Which acquired repetition of an M4Raw group a training sample serves as its input.

``first`` serves repetition 0, as the loader always has. ``random`` draws one of the
loaded repetitions per sample, so a slice is trained on every noise draw the scanner
recorded instead of one. Under ``phase_aligned_mean`` the target is unchanged apart from
its phase frame: it is still the mean over all repetitions, aligned to the chosen input.
Under ``rep_pair`` the input and target are drawn together as an ordered pair by
:mod:`spectramr.data.m4raw.pair_draw`, not by the stream below.

The ``phase_aligned_mean`` draw uses a private NumPy generator seeded from ``torch.initial_seed()``. That
seed already separates what must be independent: ``seed_everything`` offsets it by
the DDP rank, and ``DataLoader`` gives each worker ``base_seed + worker_id`` with a
fresh ``base_seed`` per iterator, so ranks, workers and epochs draw differently while
a run stays reproducible from ``run.seed``. No global RNG is consumed, so the masks,
augmentations and r2r draws that share those streams are not shifted by the knob.
"""

from __future__ import annotations

import os

import numpy as np
import torch

from spectramr.config.schemas.target_composition_rules import (
    TargetCompositionFacts,
    input_repetition_refusals,
)

__all__ = [
    "VALID_INPUT_REPETITIONS",
    "InputRepetitionDraw",
    "input_first",
    "validate_input_repetition",
]

#: ``first``: repetition 0 (legacy). ``random``: one loaded repetition per sample.
VALID_INPUT_REPETITIONS: frozenset[str] = frozenset({"first", "random"})

#: Mixed into the torch seed so this stream is not a copy of torch's own sequence.
_SALT = 0x4D345250  # "M4RP"


def validate_input_repetition(
    value: str,
    *,
    target_mode: str,
    use_repetitions: bool,
    single_contrast: bool,
    nex_target_exclude_input: bool,
    has_coil_maps: bool,
    n2n_pairing: str | None = None,
) -> str:
    """Return ``value`` or raise when it is unknown or would go unread.

    The legal compositions are owned by
    :func:`~spectramr.config.schemas.target_composition_rules.input_repetition_refusals`,
    which the schema validator asks too. ``random`` is read under ``phase_aligned_mean``
    without leave-one-out (the input rotates) and under ``rep_pair`` with leave-one-out
    (an ordered pair is drawn, :mod:`m4raw_pair_draw`).
    """
    if value not in VALID_INPUT_REPETITIONS:
        raise ValueError(
            f"[M4Raw] Unknown input_repetition: {value!r}. "
            f"Valid: {sorted(VALID_INPUT_REPETITIONS)}."
        )
    reasons = input_repetition_refusals(
        TargetCompositionFacts(
            target_mode=target_mode,
            input_repetition=value,
            nex_target_exclude_input=nex_target_exclude_input,
            n2n_pairing=n2n_pairing,
            use_repetitions=use_repetitions,
            single_contrast=single_contrast,
            has_coil_maps=has_coil_maps,
        )
    )
    if reasons:
        raise ValueError("[M4Raw] " + "; ".join(reasons) + ". Use input_repetition: first.")
    return value


def input_first(n_loaded: int) -> int:
    """The legacy choice: repetition 0 of whatever loaded."""
    del n_loaded
    return 0


class InputRepetitionDraw:
    """Per-sample input-repetition chooser for one dataset instance.

    The generator is created lazily and re-created whenever the process or its torch
    seed changes, so a forked worker never replays the parent's stream and a
    respawned worker (new ``base_seed`` each epoch) starts a new one. Within one
    process the stream advances, which reshuffles epochs under ``num_workers=0`` and
    persistent workers alike.
    """

    def __init__(self, mode: str) -> None:
        if mode not in VALID_INPUT_REPETITIONS:
            raise ValueError(
                f"[M4Raw] Unknown input_repetition: {mode!r}. "
                f"Valid: {sorted(VALID_INPUT_REPETITIONS)}."
            )
        self.mode = mode
        self._rng: np.random.Generator | None = None
        self._key: tuple[int, int] | None = None

    def __call__(self, n_loaded: int) -> int:
        """Index into the loaded repetitions of the input for this sample."""
        if n_loaded < 1:
            raise ValueError("[M4Raw] no repetitions loaded to choose an input from.")
        if self.mode == "first" or n_loaded == 1:
            return input_first(n_loaded)
        key = (os.getpid(), int(torch.initial_seed()))
        if self._rng is None or self._key != key:
            self._rng = np.random.default_rng([key[1] % 2**63, _SALT])
            self._key = key
        return int(self._rng.integers(n_loaded))

    def __getstate__(self) -> dict:
        """Ship the mode, never a stream: every process seeds its own."""
        return {"mode": self.mode, "_rng": None, "_key": None}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
