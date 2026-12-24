"""Poisson-disc masks through the real path: shape and dtype, the distance rule, the exact mask
count and achieved R, determinism per seed, independence of the thread count and a pinned digest."""

from __future__ import annotations

import hashlib
import math
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from spectramr.data import rep_mask_patterns as rmp
from spectramr.infrastructure.physics.sampling import MaskGenerator
from spectramr.infrastructure.physics.sampling.mask_generator import poisson_backend as pb

H, W, R, CF, SEEDS = 64, 48, 4.0, 0.125, 96


def _problem() -> tuple[torch.Tensor, torch.Tensor, int]:
    support = torch.zeros(W, dtype=torch.bool)
    support[4 : W - 4] = True
    grid = support[None].expand(H, W).clone()
    calib = rmp.calibration_region(H, W, CF) & grid
    return grid, calib, round(int(grid.sum()) / R)


def assert_distance_rule(kept: torch.Tensor, radius: float) -> None:
    """No kept pair closer than ``min(q_i, q_j) / 4``, the order-free form of the rule."""
    ky = (torch.arange(H, dtype=torch.float64) - H // 2) / (H / 2)
    kx = (torch.arange(W, dtype=torch.float64) - W // 2) / (W / 2)
    rho = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).clamp(max=1.0)
    q = torch.round(4.0 * radius * (1.0 + 3.0 * rho)).numpy().astype(np.int64)
    k = kept.numpy()
    reach = max(0, math.ceil(int(q.max()) / 4) - 1)
    for dy in range(reach + 1):
        for dx in range(-reach, reach + 1):
            if (dy, dx) <= (0, 0):
                continue
            ya, yb = slice(0, H - dy), slice(dy, H)
            xa, xb = slice(max(0, -dx), W - max(0, dx)), slice(max(0, dx), W + min(0, dx))
            limit = np.minimum(q[ya, xa], q[yb, xb])
            bad = k[ya, xa] & k[yb, xb] & (16 * (dy * dy + dx * dx) < limit * limit)
            assert not bad.any(), f"distance rule violated at offset ({dy}, {dx})"


def _masks(grid, calib, count) -> list[torch.Tensor]:
    return [
        rmp._draw_poisson(grid, calib, count, rmp.seeded_generator("t", i)) for i in range(SEEDS)
    ]


def assert_seeds_vary(grid: torch.Tensor, calib: torch.Tensor, count: int) -> None:
    """One mask per seed: repeatable, different across seeds and between independent M1 and M2."""
    cores = [pb.variable_density_poisson_disc(grid, 1.5, rmp.seeded_generator(i)) for i in (0, 1)]
    assert not torch.equal(*cores), "two seeds drew one saturated set"
    a, b = (rmp._draw_poisson(grid, calib, count, rmp.seeded_generator("d", 0)) for _ in range(2))
    assert torch.equal(a, b), "the same seed drew two masks"
    c = rmp._draw_poisson(grid, calib, count, rmp.seeded_generator("d", 1))
    assert not torch.equal(a, c), "two seeds drew one mask"
    kw = {"acceleration": R, "center_fraction": CF, "mode": "independent", "keys": ("k",)}
    m1, m2, _ = rmp.draw_rep_masks_2d("poisson_disk", grid[0], H, **kw)
    assert not torch.equal(m1, m2), "independent M2 equals M1"


def test_shape_dtype_count_centre_and_achieved_r():
    grid, calib, count = _problem()
    for mask in _masks(grid, calib, count)[:16]:
        assert mask.shape == (H, W) and mask.dtype == torch.bool
        assert not (mask & ~grid).any() and bool((mask | ~calib).all())
        assert int(mask.sum()) == count
    m1, _, achieved = rmp.draw_rep_masks_2d(
        "poisson_disk", grid[0], H, acceleration=R, center_fraction=CF, mode="same", keys=("k",)
    )
    assert abs(achieved / R - 1.0) <= rmp.R_TOLERANCE and int(m1.sum()) == count


def test_the_saturated_set_respects_the_distance_rule():
    allowed = _problem()[0]
    for i in range(8):
        kept = MaskGenerator.variable_density_poisson_disc(allowed, 1.5, rmp.seeded_generator(i))
        assert_distance_rule(kept, 1.5)


def test_the_distance_checker_is_red_on_a_planted_neighbour():
    kept = torch.zeros(H, W, dtype=torch.bool)
    kept[H // 2, W // 2] = kept[H // 2, W // 2 + 1] = True
    with pytest.raises(AssertionError, match="distance rule"):
        assert_distance_rule(kept, 1.5)


def test_deterministic_per_seed_and_distinct_across_seeds():
    assert_seeds_vary(*_problem())


_BATCH = """
import numpy as np, spectramr_io.masks as n
allowed = np.ones((64, 48), dtype=bool)
print(n.poisson_disc(allowed, 1.0, 16, 7).tobytes().hex())
"""


def _batch_under(threads: str) -> str:
    environ = {**os.environ, "RAYON_NUM_THREADS": threads}
    run = subprocess.run(
        [sys.executable, "-c", _BATCH], capture_output=True, text=True, env=environ, timeout=120
    )
    assert run.returncode == 0, run.stderr
    return run.stdout.strip()


def test_the_batched_kernel_does_not_depend_on_the_thread_count():
    one, four = _batch_under("1"), _batch_under("4")
    assert one == four
    native = pb._masks()
    allowed = np.ones((64, 48), dtype=bool)
    batched = native.poisson_disc(allowed, 1.0, 16, 7)
    per_item = [native.poisson_disc(allowed, 1.0, 1, 7, first_index=i)[0] for i in range(16)]
    assert np.array_equal(batched, np.stack(per_item))  # the inline B=1 path is the same draw
    assert bytes.fromhex(one) == batched.tobytes()


#: sha256 of the masks below, drawn before the backend records replaced the per-caller tables.
_PINNED = "b07659b1d4bc3cee82cdec4c504635c09c260b10bf8b6cf64efbeb3190c70b1a"


def test_the_production_draw_is_bit_identical_to_the_pinned_masks():
    digest = hashlib.sha256()
    for width, height, accel in ((48, 64, 4.0), (37, 53, 6.0)):
        support = torch.ones(width, dtype=torch.bool)
        support[:3] = support[-2:] = False
        for mode in ("independent", "complementary"):
            for s in range(3):
                m1, m2, achieved = rmp.draw_rep_masks_2d(
                    "poisson_disk",
                    support,
                    height,
                    acceleration=accel,
                    center_fraction=0.125,
                    mode=mode,
                    keys=("pin", s),
                )
                digest.update(m1.numpy().tobytes())
                digest.update(m2.numpy().tobytes())
                digest.update(repr(achieved).encode())
        grid = support[None].expand(height, width).clone()
        for s in range(3):
            kept = MaskGenerator.variable_density_poisson_disc(grid, 1.5, rmp.seeded_generator(s))
            digest.update(kept.numpy().tobytes())
    assert digest.hexdigest() == _PINNED
