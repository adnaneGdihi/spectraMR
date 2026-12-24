"""Characterization of the static line masks: ``spectramr_io.masks`` against the frozen torch/NumPy owner.

Deterministic families are bitwise the owner's. Random ones draw from Philox instead of MT19937, so
they match in budget, calibration band, support and per-line inclusion probability, not in lines.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from spectramr.infrastructure.physics.sampling import MaskGenerator, MaskType
from tests.unit.infrastructure.physics._torch_line_mask_reference import TorchLineMasks

SEEDS = 300
_REF = {
    MaskType.CARTESIAN_LINES: "generate_cartesian",
    MaskType.UNIFORM_CARTESIAN: "generate_cartesian",
    MaskType.EQUISPACED: "generate_equispaced",
    MaskType.GAUSSIAN: "generate_gaussian",
    MaskType.RANDOM: "generate_random",
    MaskType.VARIABLE_DENSITY: "generate_variable_density",
    MaskType.CARTESIAN_PERIPHERAL: "generate_peripheral",
}


def _ours(mt: MaskType, n: int, accel: float, seed: int, **kw) -> np.ndarray:
    return MaskGenerator(seed=seed).generate_mask(mt, (n, 4), accel, **kw)[:, 0].numpy()


def _owner(mt: MaskType, n: int, accel: float, seed: int, **kw) -> np.ndarray:
    return getattr(TorchLineMasks(seed), _REF[mt])((n, 4), accel, **kw)[:, 0].numpy()


def _marginals_differ(a: np.ndarray, b: np.ndarray, z_max: float = 5.0) -> bool:
    """Whether per-line inclusion rates of ``(seeds, n)`` stacks differ beyond sampling noise."""
    pa, pb = a.mean(0), b.mean(0)
    pooled = np.clip((pa + pb) / 2, 1e-3, 1 - 1e-3)
    z = np.abs(pa - pb) / np.sqrt(2 * pooled * (1 - pooled) / len(a))
    return bool((z > z_max).any())


@pytest.mark.parametrize(
    ("mt", "knob"),
    [
        (MaskType.EQUISPACED, "center_fraction"),
        (MaskType.CARTESIAN_PERIPHERAL, "center_skip_fraction"),
    ],
)
def test_deterministic_families_are_bitwise_the_owner(mt, knob) -> None:
    for n, accel, cf in itertools.product(
        (16, 31, 64, 65, 256), (1.0, 2.5, 4.0, 8.0), (0.0, 0.08, 0.25)
    ):
        np.testing.assert_array_equal(
            _ours(mt, n, accel, 0, **{knob: cf}), _owner(mt, n, accel, 0, **{knob: cf})
        )


@pytest.mark.parametrize(
    "mt",
    [MaskType.CARTESIAN_LINES, MaskType.GAUSSIAN, MaskType.RANDOM, MaskType.VARIABLE_DENSITY],
)
def test_random_families_match_budget_band_and_marginals(mt) -> None:
    for n, accel, cf in ((64, 4.0, 0.08), (96, 3.0, 0.1), (65, 8.0, 0.08)):
        ours = np.stack([_ours(mt, n, accel, s, center_fraction=cf) for s in range(SEEDS)])
        owner = np.stack([_owner(mt, n, accel, s, center_fraction=cf) for s in range(SEEDS)])
        np.testing.assert_array_equal(ours.sum(1), owner.sum(1))
        np.testing.assert_array_equal(ours.min(0), owner.min(0))
        assert not _marginals_differ(ours, owner)


def test_the_marginal_check_goes_red_on_a_shifted_density() -> None:
    owner = np.stack([_owner(MaskType.GAUSSIAN, 64, 4.0, s) for s in range(SEEDS)])
    shifted = np.roll(owner, 5, axis=1)
    assert _marginals_differ(shifted, owner)


def test_a_full_budget_over_a_zero_weight_line_raises_in_both() -> None:
    with pytest.raises(ValueError):
        _owner(MaskType.VARIABLE_DENSITY, 6, 1.0, 1, center_fraction=0.0)
    with pytest.raises(ValueError):
        _ours(MaskType.VARIABLE_DENSITY, 6, 1.0, 1, center_fraction=0.0)


def test_a_seed_reproduces_and_another_seed_differs() -> None:
    a, b, c = (_ours(MaskType.CARTESIAN_LINES, 64, 4.0, s) for s in (5, 5, 6))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_the_call_seed_is_used_when_the_generator_has_none() -> None:
    gen = MaskGenerator()
    a = gen.generate_mask(MaskType.GAUSSIAN, (64, 4), 4.0, seed=3)
    np.testing.assert_array_equal(
        a, MaskGenerator(seed=3).generate_mask(MaskType.GAUSSIAN, (64, 4), 4.0)
    )


def test_shapes_follow_the_owner_and_a_bad_rank_raises() -> None:
    gen = MaskGenerator(seed=0)
    assert gen.generate_mask(MaskType.RANDOM, (3, 48, 40), 4.0).shape == (48, 40)
    assert gen.generate_mask(MaskType.VARIABLE_DENSITY, (3, 48, 40), 4.0).shape == (48, 40)
    assert gen.generate_mask(MaskType.CARTESIAN_PERIPHERAL, (3, 48, 40), 4.0).shape == (3, 48, 40)
    assert gen.generate_mask(MaskType.EQUISPACED, (48, 40), 4.0).dtype == torch.float32
    with pytest.raises(ValueError, match="shape"):
        gen.generate_mask(MaskType.EQUISPACED, (2, 3, 48, 40), 4.0)
