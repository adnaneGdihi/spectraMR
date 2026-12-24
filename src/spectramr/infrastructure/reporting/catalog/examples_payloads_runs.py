"""Synthetic run directories and comparison tables for the weights, PNG and comparison figures.

Split out of :mod:`spectramr.infrastructure.reporting.catalog.examples_payloads`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .examples_payloads import make_phantom


def make_checkpoint_runs(
    n_arms: int = 2, steps: tuple[int, ...] = (50, 2000, 4000)
) -> dict[str, Any]:
    """Run directories holding tiny safetensors checkpoints (``best`` plus periodic steps)."""
    import tempfile

    import torch
    from safetensors.torch import save_file

    root = Path(tempfile.mkdtemp(prefix="report_example_ckpt_"))
    runs: dict[str, Any] = {}
    for a in range(n_arms):
        folder = root / f"arm{a}" / "checkpoints"
        folder.mkdir(parents=True)
        gen = torch.Generator().manual_seed(a)
        theta = {
            f"{g}.{i}.weight": torch.randn(8, 8, generator=gen)
            for g in ("encoder", "decoder")
            for i in range(3)
        }
        for k, step in enumerate((*steps, None)):
            moved = {
                f"{n}:models.generator.{name}": w
                + 0.05 * (k + 1) * torch.randn(w.shape, generator=gen)
                for n, (name, w) in enumerate(theta.items())
            }
            moved[f"{len(moved)}:optim.generator.state[0].step"] = torch.tensor(1.0)
            save_file(
                moved,
                str(
                    folder
                    / ("best.safetensors" if step is None else f"step_{step:08d}.safetensors")
                ),
            )
        runs[f"arm{a}"] = root / f"arm{a}"
    return runs


def make_png_run(n_passes: int = 4, size: int = 48) -> Any:
    """A run directory with the validation PNG pairs every pass writes."""
    import tempfile

    from matplotlib import cm, colors

    from spectramr.data.plane.writers.service import WRITER

    gray = cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap="gray")
    run = Path(tempfile.mkdtemp(prefix="report_example_png_"))
    real, fake = run / "logs" / "metrics" / "real_images", run / "logs" / "metrics" / "fake_images"
    real.mkdir(parents=True)
    fake.mkdir(parents=True)
    rng = np.random.default_rng(2)
    target = make_phantom(size, seed=0)
    for k in range(n_passes):
        stem = f"validation_epoch{k:03d}_step{(k + 1) * 2000:06d}_20260101_000000"
        WRITER.write_image(real / f"{stem}_real_000.png", gray.to_rgba(target, bytes=True))
        noisy = np.clip(target + rng.normal(0, 0.2 / (k + 1), target.shape), 0, 1)
        WRITER.write_image(fake / f"{stem}_fake_000.png", gray.to_rgba(noisy, bytes=True))
    return run


def make_phase_table() -> pd.DataFrame:
    """Two arms, three metrics, across training, validation and inference (spread on two phases)."""
    rows = [
        {
            "arm": arm,
            "phase": phase,
            "metric": metric,
            "mean": base + shift + 0.5 * i,
            "std": 0.0 if phase == "val" else 0.15,
            "n": 1 if phase == "val" else 20,
            "unit": "example",
            "step": 100,
            "direction": "lower" if metric == "cjv" else "higher",
        }
        for arm, shift in (("a", 0.0), ("b", 1.0))
        for i, (metric, base) in enumerate((("psnr", 30.0), ("ssim", 0.8), ("cjv", 0.4)))
        for phase in ("train", "val", "test")
    ]
    frame = pd.DataFrame(rows)
    frame.loc[frame["phase"] == "val", "std"] = float("nan")
    return frame


def make_paired_subjects() -> dict:
    """``{(phase, metric, variant): PairedSubjects}`` for arms b and c against baseline a."""
    from spectramr.infrastructure.reporting.per_subject_stats import PairedSubjects

    rng = np.random.default_rng(5)
    out = {}
    for phase in ("val", "test"):
        for metric, base in (("psnr", 30.0), ("nmse", 0.05)):
            for variant, effect in (("b", 0.8), ("c", -0.2)):
                subjects = [f"s{i}" for i in range(8)]
                b = base + rng.normal(0, 1.0 if metric == "psnr" else 0.01, 8)
                a = (
                    b
                    + effect * (1 if metric == "psnr" else -0.01)
                    + rng.normal(0, 0.2 if metric == "psnr" else 0.002, 8)
                )
                table = pd.DataFrame({"a": a, "b": b}, index=pd.Index(subjects, name="subject_id"))
                out[(phase, metric, variant)] = PairedSubjects(
                    table=table,
                    n_slices=8,
                    nonfinite_dropped={"a": 0, "b": 0},
                    unpaired_slices={"a": 0, "b": 0},
                    scale="metric",
                )
    return out


def make_paired_rows() -> pd.DataFrame:
    """The ``paired_stats.csv`` rows of :func:`make_paired_subjects`, tested with the real code."""
    from spectramr.infrastructure.reporting.comparison.contrast_stats import (
        PAIRED_COLUMNS,
        _row,
        apply_holm,
    )
    from spectramr.infrastructure.reporting.per_subject_stats import compare_subjects

    rows = []
    for (phase, metric, variant), paired in make_paired_subjects().items():
        rows.append(
            _row(
                "example",
                metric,
                variant,
                "a",
                paired,
                compare_subjects(paired, n_bootstrap=200),
                "family",
                phase,
                (None, None),
            )
        )
    apply_holm(rows)
    return pd.DataFrame(rows, columns=list(PAIRED_COLUMNS))
