"""Position codes in physical k-space units for the token backbones (``token_positions``).

A learned table gives each token an arbitrary vector, so nothing tells the trunk that
the token at ``-k`` holds the conjugate partner of the token at ``k`` (a real image has
``X(-k) = conj(X(k))``), nor how far a token lies from the data. This code is a fixed
function of physics instead:

* Fourier features of the token's signed frequency ``k`` in cycles/FOV (bins from the DC
  bin ``N // 2`` that ``fft2c`` uses), at frequencies fixed in those units so the code
  means the same frequency at any matrix size. The cos features are even in ``k`` and the
  sin features odd, each with its own projection and the odd one bias-free, so
  ``pos(k) = E + O`` and ``pos(-k) = E - O`` exactly: the ``-k`` pairing is explicit.
* ``log1p |k|`` and ``log1p`` of the distance, in lines, to the nearest measured line,
  read from the ``mask`` the backbone receives. Both join the even projection.

Patch tokens carry their tile centre, ``p j + (p - 1) / 2 - N // 2`` on the even grid and
one bin further on the odd grid, whose crop dropped index 0; on the odd grid the centres
run symmetrically about DC, so token ``(i, j)`` and ``(G-1-i, G-1-j)`` are partners. The
patch backbones are not told the phase-encode axis, so they take the distance along each
axis; for a line mask the readout-axis distance is 0. A tile's distance is the smallest
over its lines.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import ClassVar, get_args

import torch
import torch.nn as nn
import torch.nn.functional as F

from spectramr.models.generators.token_geometry import POSITION_PARTS, GridKind


def distance_to_measured(support: torch.Tensor) -> torch.Tensor:
    """``[B, N]`` bool -> ``[B, N]`` float: lines to the nearest True, 0 on True.

    A forward and a backward running max of the last measured index; not circular. A row
    with no measured line reads ``N`` everywhere.
    """
    b, n = support.shape
    idx = torch.arange(n, device=support.device).expand(b, n)
    far = torch.full_like(idx, -n)
    before = torch.where(support, idx, far).cummax(dim=1).values
    after = torch.where(support.flip(1), idx, far).cummax(dim=1).values
    dist = torch.minimum(idx - before, (idx - after).flip(1))
    return dist.clamp(max=n).to(torch.float32)


def position_modules(
    kind: str,
    feature_domain: str,
    learned: Callable[[], nn.Module],
    physical: Callable[[], nn.Module],
) -> tuple[nn.Module | None, nn.Module | None]:
    """The learned table and the physical code ``kind`` builds; an unknown kind raises."""
    if kind not in POSITION_PARTS:
        raise ValueError(f"token_positions={kind!r}; expected one of {list(POSITION_PARTS)}.")
    use_learned, use_physical = POSITION_PARTS[kind]
    if use_physical and feature_domain != "kspace":
        raise ValueError(
            f"token_positions: {kind} codes k-space frequency; feature_domain="
            f"{feature_domain!r} has none (use force_pure_kspace: true)."
        )
    return (learned() if use_learned else None, physical() if use_physical else None)


class FourierPositionCode(nn.Module):
    """Even and odd projections of Fourier features of ``k``, plus even extra features.

    Weights sit directly on this module so its ``position`` category claims all of them.
    """

    weight_decay_category: ClassVar[str] = "position"

    def __init__(self, dim: int, axes: int, n_freq: int, extras: int) -> None:
        super().__init__()
        # Periods 2 bins .. 2**(1 + (n_freq-1)/2) bins, fixed in cycles/FOV.
        freqs = torch.pi * 2.0 ** (-torch.arange(n_freq, dtype=torch.float32) / 2)
        self.register_buffer("freqs", freqs, persistent=False)
        self.cos_weight = nn.Parameter(torch.empty(dim, axes * n_freq))
        self.sin_weight = nn.Parameter(torch.empty(dim, axes * n_freq))
        self.extra_weight = nn.Parameter(torch.empty(dim, extras))
        self.offset = nn.Parameter(torch.zeros(dim))
        for weight in (self.cos_weight, self.sin_weight, self.extra_weight):
            nn.init.trunc_normal_(weight, std=0.02)

    def parts(self, k: torch.Tensor, extra: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``k [..., axes]``, ``extra [..., extras]`` -> (even ``E``, odd ``O``), ``[..., D]``."""
        phase = (k.unsqueeze(-1) * self.freqs).flatten(-2)
        even = F.linear(phase.cos(), self.cos_weight) + F.linear(
            extra, self.extra_weight, self.offset
        )
        return even, F.linear(phase.sin(), self.sin_weight)


def _log_distance(support: torch.Tensor) -> torch.Tensor:
    return torch.log1p(distance_to_measured(support))


class PhysicalPatchPositions(nn.Module):
    """Physical code of patch tokens on the even or the odd DC-centred grid."""

    weight_decay_category: ClassVar[str] = "position"

    def __init__(self, dim: int, grid: str, patch: int, n_freq: int = 16) -> None:
        super().__init__()
        if grid not in get_args(GridKind):
            raise ValueError(f"token_grid={grid!r}; expected one of {get_args(GridKind)}.")
        self.odd = int(grid == "odd_dc_centred")
        self.patch = int(patch)
        self.code = FourierPositionCode(dim, 2, n_freq, 3)

    def centres(self, tokens: int, device: torch.device | None = None) -> torch.Tensor:
        """Signed frequency, in bins, of each token centre along one axis of ``tokens``."""
        p = self.patch
        n = tokens * p + self.odd
        index = torch.arange(tokens, dtype=torch.float32, device=device)
        return index * p + (p - 1) / 2 + self.odd - n // 2

    def parts(self, grid: tuple[int, int], mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(``E``, ``O``) for ``grid`` tokens: ``[B, gh, gw, D]`` and ``[gh, gw, D]``."""
        gh, gw = grid
        p, o = self.patch, self.odd
        if mask is None or mask.dim() != 4:
            raise ValueError(
                "token_positions: physical needs the 4D k-space mask [B, C, H, W] in the "
                f"backbone forward; got {None if mask is None else tuple(mask.shape)}."
            )
        if tuple(mask.shape[-2:]) != (gh * p + o, gw * p + o):
            raise ValueError(
                f"mask {tuple(mask.shape[-2:])} does not match the {gh}x{gw} token grid."
            )
        field = mask.bool().any(dim=1)[..., o:, o:]
        b = field.shape[0]
        rows = _log_distance(field.any(dim=-1)).reshape(b, gh, p).amin(-1)
        cols = _log_distance(field.any(dim=-2)).reshape(b, gw, p).amin(-1)
        ky, kx = self.centres(gh, mask.device), self.centres(gw, mask.device)
        k = torch.stack(torch.meshgrid(ky, kx, indexing="ij"), dim=-1)
        extra = torch.stack(
            [
                torch.log1p(k.norm(dim=-1)).expand(b, gh, gw),
                rows[:, :, None].expand(b, gh, gw),
                cols[:, None, :].expand(b, gh, gw),
            ],
            dim=-1,
        )
        return self.code.parts(k, extra)

    def forward(self, grid: tuple[int, int], mask: torch.Tensor) -> torch.Tensor:
        """``[B, N, D]`` codes in the stem's row-major token order."""
        even, odd = self.parts(grid, mask)
        return (even + odd).flatten(1, 2)


class PhysicalLinePositions(nn.Module):
    """Physical code of line tokens; line ``i`` sits at ``k = i - N // 2``.

    Line ``i`` and line ``(N - i) mod N`` are partners; line 0 (Nyquist) is its own.
    ``kind`` is the backbone's ``token_positions``, reported for provenance.
    """

    weight_decay_category: ClassVar[str] = "position"

    def __init__(self, dim: int, n_freq: int = 16, kind: str = "physical") -> None:
        super().__init__()
        if not POSITION_PARTS.get(kind, (True, False))[1]:
            raise ValueError(f"PhysicalLinePositions: kind={kind!r} builds no physical code.")
        self.kind = kind
        self.code = FourierPositionCode(dim, 1, n_freq, 2)

    def token_geometry_record(self) -> dict[str, object]:
        """The line backbone's ``model_token_geometry`` provenance record."""
        return {"positions": self.kind}

    def parts(self, support: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``support [B, N]`` (natural line order) -> (``E [B, N, D]``, ``O [N, D]``)."""
        b, n = support.shape
        k = torch.arange(n, dtype=torch.float32, device=support.device)[:, None] - n // 2
        extra = torch.stack(
            [torch.log1p(k[:, 0].abs()).expand(b, n), _log_distance(support)], dim=-1
        )
        return self.code.parts(k, extra)

    def forward(self, support: torch.Tensor) -> torch.Tensor:
        even, odd = self.parts(support)
        return even + odd


def patch_position_code(
    learned: nn.Module | None,
    physical: PhysicalPatchPositions | None,
    grid: tuple[int, int],
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """What a patch backbone adds to its tokens: the learned table, the code, or both."""
    if physical is None:
        return learned(grid)
    code = physical(grid, mask)
    return code if learned is None else learned(grid) + code


def line_position_code(
    learned: nn.Module | None,
    physical: PhysicalLinePositions | None,
    n: int,
    support: torch.Tensor,
) -> torch.Tensor:
    """What a line backbone adds to its natural-order tokens."""
    if physical is None:
        return learned(n)
    code = physical(support)
    return code if learned is None else learned(n) + code
