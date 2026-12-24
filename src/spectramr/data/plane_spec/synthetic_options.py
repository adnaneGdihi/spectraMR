"""The ``synthetic`` route's split and ``DatasetIndex`` options, from config alone.

The dataset instantiator draws the subjects, the plane shell builds its index, and
``build_plane_spec`` records the plan, all from :func:`synthetic_split`.
"""

from __future__ import annotations

from typing import Any

from spectramr.data.precision import PrecisionPlan, precision_options


def synthetic_split(data: Any) -> dict[str, Any]:
    """The owner's draw: ``num_samples`` subjects of ``patch`` ``(H, W, D)`` (a 2-D patch gets
    ``D = 1``; none, ``(64, 64, 1)``), the first ``max(1, int(0.9 n))`` for training and the rest
    for validation, or draw 0 when none is left. ``train``/``val`` are the draw indices."""
    from spectramr.data.plane_spec.patch_plan import declared_patch_size

    n = data.sampling.num_synthetic_samples
    patch = declared_patch_size(data.sampling, "the synthetic dataset")
    if patch and len(patch) == 3:
        h, w, d = patch
    else:
        (h, w), d = (patch[:2] if patch else (64, 64)), 1
    cut = max(1, int(0.9 * n))
    train = range(min(cut, n))
    return {
        "num_samples": n,
        "patch": (int(h), int(w), int(d)),
        "train": train,
        "val": range(cut, n) if n > cut else train[:1],
    }


def synthetic_options(
    patch: tuple[int, int, int], precision: PrecisionPlan
) -> list[tuple[str, Any]]:
    """``synthetic``: the patch and the precision pair."""
    return [("patch", [int(n) for n in patch]), *precision_options(precision)]


def synthetic_split_options(
    data: Any, *, validation: bool, precision: PrecisionPlan
) -> tuple[str, list[tuple[str, Any]]]:
    return "synthetic", synthetic_options(synthetic_split(data)["patch"], precision)
