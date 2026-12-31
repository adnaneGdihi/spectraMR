"""The simulated fingerprints are the owners' signals at parameters between the atoms."""

from __future__ import annotations

import numpy as np
import pytest

from spectramr.data.index.solver_items_index import build_solver_items_index
from tests.unit.data._series_items import load

build = load("build_simulated_mrf_items")
CLEAN = 1e9


def test_a_bloch_voxel_is_the_spoiled_steady_state_with_the_phase_of_its_field() -> None:
    item = build.bloch(0.0, CLEAN, np.random.default_rng(0))
    at = (20, 30)
    t1, t2, b0 = (item["references"][n][0][at] for n in ("t1", "t2", "b0"))
    a, tr, te = (np.array([p[k] for p in build.schedule()]) for k in ("alpha", "TR", "TE"))
    e1, a = np.exp(-tr / t1), np.deg2rad(a)
    want = np.sin(a) * (1 - e1) / (1 - np.cos(a) * e1) * np.exp((2j * np.pi * b0 * 1e-3 - 1 / t2) * te)  # fmt: skip
    got = item["data"][(slice(None), *at)]
    assert np.allclose(got / got[0], want / want[0], rtol=1e-5)
    table = item["arrays"]["table"][0]
    assert (np.abs(table - [t1, t2, b0]).max(1) > 0).all()


def test_the_echo_train_at_the_nominal_b1_is_a_t2_decay() -> None:
    train = build._train(np.array([[80.0]]), np.array([[1.0]]))[:, 0, 0]
    echo = build.SPACING_MS * np.arange(1, build.ECHOES + 1)
    assert np.allclose(np.abs(train), np.exp(-echo / 80), rtol=1e-4)


def test_the_kspace_keeps_a_random_half_and_unit_maps() -> None:
    item = build.bloch_kspace(0.0, CLEAN, np.random.default_rng(0))
    mask, maps = item["arrays"]["mask"][0], item["arrays"]["maps"][0]
    assert mask.mean() == pytest.approx(0.5, abs=0.01) and (mask[0] != mask[1]).any()
    assert not item["data"][:, 0][~mask].any()
    assert np.allclose((np.abs(maps) ** 2).sum(0), 1)


@pytest.mark.parametrize("kind", build.KINDS)
def test_a_build_is_marked(tmp_path, kind) -> None:
    out = ["--out", str(tmp_path / "x"), "--manifest", str(tmp_path / "x.json")]
    build.main(["--kind", kind, "--items", "2", *out])
    records = build_solver_items_index(tmp_path / "x.json")
    assert len(records) == 2 and all(r["solver_item"].simulated for r in records)
