"""Move a KAN layer's splines onto another knot grid without changing the functions they draw."""

from __future__ import annotations

import copy
from collections.abc import Mapping

import torch

__all__ = ["regrid", "state_on_grids_of"]

#: Fit points inside each knot interval; a cubic piece needs four.
_PER_INTERVAL = 6


@torch.no_grad()
def regrid(layer: torch.nn.Module, grid: torch.Tensor) -> None:
    """Give ``layer`` the knots ``grid`` and the coefficients that reproduce its splines on them.

    Every input-output pair has its own one-variable spline, so each input dimension is one least-squares
    problem over points of the new grid's domain. Points outside the old domain carry no weight: a
    spline falls to zero there, and fitting that drop spoils the curve inside. Solved on the CPU: CUDA
    has no rank-revealing driver, and quantile knots can coincide.
    """
    order = layer.spline_order
    knots = grid.to(layer.grid)[:, order : grid.shape[1] - order]  # [in_dim, intervals + 1]
    share = (torch.arange(_PER_INTERVAL, device=knots.device) + 0.5) / _PER_INTERVAL
    points = (knots[:, :-1, None] + knots.diff(dim=1)[..., None] * share).flatten(1).T
    old = layer.grid[:, order : grid.shape[1] - order]
    inside = ((points >= old[:, 0]) & (points <= old[:, -1])).T[..., None]  # [in_dim, points, 1]
    curves = torch.einsum("nic,oic->ino", layer.b_splines(points), layer.spline_weight) * inside
    layer.grid.copy_(grid)
    bases = layer.b_splines(points).transpose(0, 1) * inside  # [in_dim, points, coef_count]
    fit = torch.linalg.lstsq(bases.double().cpu(), curves.double().cpu(), driver="gelsd").solution
    layer.spline_weight.data.copy_(fit.permute(2, 0, 1))


def state_on_grids_of(
    model: torch.nn.Module, state: Mapping[str, torch.Tensor], reference: Mapping[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """``state`` with every KAN layer of ``model`` moved onto the knots that ``reference`` holds.

    Coefficients of two weight sets may be mixed only on one grid. ``model`` supplies the layers'
    shapes; neither it nor ``state`` is changed, and a layer already on the grid is passed through.
    """
    out = dict(state)
    for name, layer in model.named_modules(remove_duplicate=False):
        if not hasattr(layer, "ema_follow"):
            continue
        prefix = f"{name}." if name else ""
        grid = reference[f"{prefix}grid"]
        if torch.equal(state[f"{prefix}grid"], grid.to(state[f"{prefix}grid"])):
            continue
        moved = copy.deepcopy(layer)
        moved.load_state_dict({key: state[prefix + key] for key in layer.state_dict()})
        regrid(moved, grid)
        out.update({prefix + key: value.detach() for key, value in moved.state_dict().items()})
    return out
