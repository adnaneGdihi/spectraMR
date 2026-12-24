"""The run page's embedding panel: a PCA that separates planted clusters, passes in order."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from spectramr.infrastructure.reporting.hub.embedding_assets import embeddings, pca_2d


def _write(d: Path, name: str, feats: np.ndarray, contrast: list[str]) -> None:
    n = len(feats)
    np.savez(
        d / name,
        features=feats.astype(np.float32),
        contrast=np.asarray(contrast),
        subject_id=np.asarray([f"s{i}" for i in range(n)]),
        R=np.full(n, 4.0, np.float32),
        module_path=np.asarray("backbone.norm_bottleneck"),
        pooling=np.asarray("spatial_mean"),
    )


def test_pca_separates_two_planted_clusters_on_pc1(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    centre = rng.normal(size=16) * 5
    a = rng.normal(size=(40, 16)) * 0.1 + centre
    b = rng.normal(size=(40, 16)) * 0.1 - centre
    d = tmp_path / "analysis" / "embeddings"
    d.mkdir(parents=True)
    _write(d, "val_iter00000010.npz", np.vstack([a, b]), ["T1"] * 40 + ["T2"] * 40)
    _write(d, "val_iter00000002.npz", np.vstack([a, b]), [""] * 80)
    _write(d, "test_iter00000010.npz", np.vstack([a, b]), ["T1"] * 80)
    e = embeddings(tmp_path)
    assert list(e) == ["val @ 2", "val @ 10", "test @ 10"]
    p = e["val @ 10"]
    x = np.asarray(p["x"])
    assert x[:40].max() < x[40:].min() or x[:40].min() > x[40:].max()
    assert p["share"][0] > 0.95 and p["colour_by"] == "contrast"
    assert e["val @ 2"]["colour_by"] == "subject_id"  # no contrast named -> subject


def test_rows_are_capped_and_a_run_without_npz_has_none(tmp_path: Path) -> None:
    d = tmp_path / "analysis" / "embeddings"
    d.mkdir(parents=True)
    _write(d, "val_iter00000001.npz", np.random.default_rng(1).normal(size=(50, 4)), ["T1"] * 50)
    assert embeddings(tmp_path, max_rows=10)["val @ 1"]["n"] == 10
    assert embeddings(tmp_path / "missing") is None


def test_only_the_latest_val_passes_and_every_test_pass_are_inlined(tmp_path: Path) -> None:
    d = tmp_path / "analysis" / "embeddings"
    d.mkdir(parents=True)
    feats = np.random.default_rng(2).normal(size=(5, 3))
    for it in (1, 2, 3):
        _write(d, f"val_iter{it:08d}.npz", feats, ["T1"] * 5)
    _write(d, "test_iter00000003.npz", feats, ["T1"] * 5)
    assert list(embeddings(tmp_path, last_val=2)) == ["val @ 2", "val @ 3", "test @ 3"]
    assert list(embeddings(tmp_path, last_val=5)) == ["val @ 1", "val @ 2", "val @ 3", "test @ 3"]


def test_pca_of_one_feature_pads_the_second_axis() -> None:
    proj, share = pca_2d(np.arange(6, dtype=float).reshape(6, 1))
    assert proj.shape == (6, 2) and share[1] == 0.0
