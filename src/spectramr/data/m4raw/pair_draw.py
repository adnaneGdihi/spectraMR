"""The ordered repetition pair ``(k, j != k)`` a ``rep_pair`` training sample serves.

Under ``target_mode: rep_pair`` with ``input_repetition: random`` the input is
repetition ``k`` and the target is one other repetition ``j``, drawn uniformly over the
``n(n-1)`` ordered pairs of the ``n`` repetitions that loaded. The draw is a pure
function of ``(run seed, pass index, group index)``, so it does not depend on the
number of workers, on which worker handles a group, or on whether the run resumed.

Under ``target_mode: same_repetition`` with ``input_repetition: random`` the same key
(with its own salt) draws ONE repetition, uniform over the ``n`` loaded; the target is that
repetition itself, so there is no second index to draw.

The pass index arrives through :meth:`OrderedPairDraw.set_epoch`, called by the
training queue before each subject pass; a draw requested before that raises.
"""

from __future__ import annotations

import numpy as np

__all__ = ["OrderedPairDraw", "draw_ordered_pair", "draw_repetition", "ordered_pair_from_code"]

#: Mixed into the entropy so this stream is not a copy of another seeded by ``run.seed``.
_SALT = 0x4D345050  # "M4PP"
_SALT_SINGLE = 0x4D345352  # "M4SR": the single-repetition stream is not the pair stream


def ordered_pair_from_code(n: int, u: int) -> tuple[int, int]:
    """The ordered pair numbered ``u`` in ``[0, n(n-1))``: a bijection onto ``{(k, j): k != j}``."""
    if n < 2:
        raise ValueError(f"[M4Raw] an ordered repetition pair needs n >= 2, got n={n}.")
    if not 0 <= u < n * (n - 1):
        raise ValueError(f"[M4Raw] pair code {u} is outside [0, {n * (n - 1)}).")
    k, r = divmod(u, n - 1)
    return k, r + (r >= k)


def _keyed_generator(
    seed: int, pass_index: int, group_index: int, salt: int
) -> np.random.Generator:
    """The one derivation of a draw's stream from ``(seed, pass_index, group_index)``."""
    for name, value in (("seed", seed), ("pass_index", pass_index), ("group_index", group_index)):
        if value < 0:
            raise ValueError(f"[M4Raw] {name} must be >= 0 for the repetition draw, got {value}.")
    entropy = [int(seed), int(pass_index), int(group_index), salt]
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def draw_ordered_pair(n: int, seed: int, pass_index: int, group_index: int) -> tuple[int, int]:
    """One ordered pair ``(k, j)``, uniform over ``k != j``, keyed on the run, pass and group."""
    rng = _keyed_generator(seed, pass_index, group_index, _SALT)
    return ordered_pair_from_code(n, int(rng.integers(n * (n - 1))))


def draw_repetition(n: int, seed: int, pass_index: int, group_index: int) -> int:
    """One repetition in ``[0, n)``, uniform, keyed on the run, pass and group."""
    if n < 1:
        raise ValueError(f"[M4Raw] a repetition draw needs n >= 1, got n={n}.")
    rng = _keyed_generator(seed, pass_index, group_index, _SALT_SINGLE)
    return int(rng.integers(n))


class OrderedPairDraw:
    """Per-dataset holder of the run seed and the current pass index.

    Holds plain integers only, so it pickles into workers unchanged: a worker built
    after :meth:`set_epoch` draws what the main process would draw.
    """

    def __init__(self, seed: int) -> None:
        if seed < 0:
            raise ValueError(f"[M4Raw] the pair-draw seed must be >= 0, got {seed}.")
        self.seed = int(seed)
        self.pass_index: int | None = None

    def set_epoch(self, pass_index: int) -> None:
        """Set the pass the following draws belong to."""
        if pass_index < 0:
            raise ValueError(f"[M4Raw] pass index must be >= 0, got {pass_index}.")
        self.pass_index = int(pass_index)

    def _pass(self, what: str) -> int:
        if self.pass_index is None:
            raise RuntimeError(
                f"[M4Raw] input_repetition='random' under {what} drew before "
                "set_epoch(pass_index) was called. The training queue calls it before "
                "each subject pass; a loader that never does would repeat or invent the pass."
            )
        return self.pass_index

    def __call__(self, n_loaded: int, group_index: int) -> tuple[int, int]:
        """``(k, j)`` as indices into the ``n_loaded`` repetitions of group ``group_index``."""
        pass_index = self._pass("target_mode='rep_pair'")
        return draw_ordered_pair(n_loaded, self.seed, pass_index, group_index)

    def repetition(self, n_loaded: int, group_index: int) -> int:
        """The one input repetition (also the target) of ``target_mode='same_repetition'``."""
        pass_index = self._pass("target_mode='same_repetition'")
        return draw_repetition(n_loaded, self.seed, pass_index, group_index)
