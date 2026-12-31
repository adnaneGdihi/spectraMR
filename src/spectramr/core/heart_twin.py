"""What the simulated heart takes from ``spectramr_io``, for the config checks and the items alike.
All data is SIMULATED."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from spectramr.core.native_extension import extension_submodule

__all__ = ["CAVITY", "CLASSES", "heart_function", "instants", "library", "pixel_classes"]

#: The label map of a cine, the only table of it. Papillary muscle lies in the cavity, as in clinical
#: contours, so an infarct of it is a class of its own: the infarct is both infarct classes, the muscle
#: of the wall ``wall`` and ``wall_infarct``.
CLASSES = ("background", "cavity", "wall", "wall_infarct", "papillary_infarct")
#: The classes whose area gives the volume and the ejection fraction.
CAVITY = (CLASSES.index("cavity"), CLASSES.index("papillary_infarct"))


def pixel_classes(
    cavity: torch.Tensor, wall: torch.Tensor, infarct: torch.Tensor, cells: int
) -> torch.Tensor:
    """``[F, H, W]`` classes from bool maps of the library's truth with ``cells`` cells a side in each
    pixel. The larger part of a pixel decides between cavity, wall and background, so an infarct does
    not move the outline; it is an infarct where half of that part is one. Pixels cut in half go to the
    wall and to its neighbour in turn, or every outline would shift the same way."""
    parts = torch.stack([cavity, wall, cavity & infarct, wall & infarct], 1).float()
    inside, muscle, *dead = torch.nn.functional.avg_pool2d(parts, cells).unbind(1)
    dead_cavity, dead_wall = (
        2 * v >= whole for v, whole in zip(dead, (inside, muscle), strict=True)
    )
    h, w = inside.shape[-2:]
    turn = (torch.arange(h, device=wall.device)[:, None] + torch.arange(w, device=wall.device)) % 2
    turn = 1e-3 * (2 * turn - 1)
    part = torch.stack([1 - inside - muscle + turn, inside + turn, muscle]).argmax(0)
    out = part.new_full(part.shape, CLASSES.index("background"))
    for of, name, scar, sick in (
        (1, "cavity", "papillary_infarct", dead_cavity), (2, "wall", "wall_infarct", dead_wall),
    ):  # fmt: skip
        out = out.masked_fill(part == of, CLASSES.index(name))
        out = out.masked_fill((part == of) & sick, CLASSES.index(scar))
    return out


def library(module: str, names: tuple[str, ...]) -> Any:
    user = f"the heart of data.scanner_twin needs a spectramr_io with {module}.{', '.join(names)}"
    return extension_submodule(user, module, names)


def heart_function(row: Any, cavity: float, wall: float) -> Any:
    """The library's ``HeartFunction`` of a ``heart_function`` row and its drawn factors."""
    given = {n: getattr(row, n) for n in ("scar_thickness", "border_deg")}
    return library("heart_function", ("HeartFunction",)).HeartFunction(
        ejection_fraction=row.ejection_fraction, cavity=cavity, wall=wall,
        wall_motion=row.wall_motion, **{k: v for k, v in given.items() if v is not None},
    )  # fmt: skip


def instants(contraction: Any) -> tuple[int, int] | None:
    """The first frames at end-diastole and at end-systole of the rounded ``contraction`` of each
    frame; None when a cine has no such frame."""
    at = np.asarray(contraction)
    rest, peak = np.flatnonzero(at == 0.0), np.flatnonzero(at == 1.0)
    return (int(rest[0]), int(peak[0])) if len(rest) and len(peak) else None
