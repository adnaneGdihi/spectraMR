"""``scripts/kspace_filling/p21_coil_order_check.py``: noise drawn from the committed Sigma_n passes; coil permutations are planted.

Both repetitions are one shared smooth signal plus independent noise with the committed
single-repetition covariance (a Cholesky factor of it), so the identity coil order must fit
best and rho[0,3] must land near its committed value. Swapping coils is the planted violation:
the same data read in another order must fail with the permutation named.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

from spectramr.infrastructure.physics.m4raw_noise import single_repetition_covariance

SCRIPT = (
    Path(__file__).resolve().parents[3] / "scripts" / "kspace_filling" / "p21_coil_order_check.py"
)
SPEC = importlib.util.spec_from_file_location("p21_coil_order_check", SCRIPT)
p21 = importlib.util.module_from_spec(SPEC)
sys.modules["p21_coil_order_check"] = p21
SPEC.loader.exec_module(p21)


def _noise(gen: torch.Generator, slices: int, size: int) -> torch.Tensor:
    chol = torch.linalg.cholesky(single_repetition_covariance(dtype=torch.complex128))
    real = torch.randn(slices, size, size, 4, generator=gen, dtype=torch.float64)
    imag = torch.randn(slices, size, size, 4, generator=gen, dtype=torch.float64)
    return (((real + 1j * imag) / 2**0.5) @ chol.T).permute(0, 3, 1, 2)


@pytest.fixture(scope="module")
def pair() -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    signal = torch.randn(2, 1, 96, 96, generator=gen, dtype=torch.float64) * 3
    return signal + _noise(gen, 2, 96), signal + _noise(gen, 2, 96)


def test_committed_noise_in_the_committed_order_passes(pair) -> None:
    result = p21.analyse(*pair, outer_frac=0.6)
    assert result["pass"] is True
    assert result["rel_error_identity_perm"] < result["rel_error_best_other_perm"]
    assert 0.15 <= result["rho_0_3_abs_phase_deg"][0] <= 0.35


@pytest.mark.parametrize("perm", [[1, 0, 2, 3], [0, 1, 3, 2], [2, 3, 0, 1]])
def test_planted_coil_permutation_fails_and_is_named(pair, perm: list[int]) -> None:
    result = p21.analyse(pair[0][:, perm], pair[1][:, perm], outer_frac=0.6)
    assert result["pass"] is False
    assert result["best_perm"] == str(tuple(perm))


def test_support_drops_never_acquired_lines() -> None:
    rep = torch.ones(1, 2, 16, 16, dtype=torch.complex64)
    rep[..., 5] = 0  # an unacquired column is an exact zero in every coil
    mask, kept = p21.support(rep, 0.5)
    assert not bool(mask[:, 5].any())
    assert 0 < kept < 1


def test_main_exit_code_follows_the_verdict(pair, tmp_path: Path, monkeypatch) -> None:
    reps = [pair[0].repeat(2, 1, 1, 1), pair[1].repeat(2, 1, 1, 1)]
    monkeypatch.setattr(
        p21, "_group_pair", lambda root, contrast, index: ("g", [Path("a.h5"), Path("b.h5")], reps)
    )
    out = tmp_path / "p21.json"
    assert p21.main(["--data-root", "x", "--out", str(out), "--outer-frac", "0.6"]) == 0
    assert json.loads(out.read_text())["pass"] is True
    swapped = [r[:, [1, 0, 2, 3]] for r in reps]
    monkeypatch.setattr(
        p21,
        "_group_pair",
        lambda root, contrast, index: ("g", [Path("a.h5"), Path("b.h5")], swapped),
    )
    assert p21.main(["--data-root", "x", "--out", str(out), "--outer-frac", "0.6"]) == 1
