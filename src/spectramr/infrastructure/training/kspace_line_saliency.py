r"""Drop-one / add-one saliency of phase-encode lines, batched into the sample axis.

For one slice with measurement :math:`y`, fully sampled k-space :math:`k`, mask :math:`M`
and per-line acquired flag :math:`a_l = [M_l \neq 0]`, the copy for line :math:`l` is

.. math::

    y^{(l)} = y\,(1 - e_l) + k\,e_l\,(1 - a_l), \qquad
    M^{(l)} = M\,(1 - e_l) + e_l\,(1 - a_l),

where :math:`e_l` is the indicator of line :math:`l` along the phase-encode dimension.
An acquired line is zeroed and its mask bit cleared (drop-one); an unacquired one takes
the true line and its bit is set (add-one). One formula covers both.

The add-one line comes from a reference that must be the measurement's own acquisition:
:func:`reference_facts` measures that on the acquired support, and :func:`plan_probes`
skips add-one (with a reason) where it fails or where the reference carries no line.
Per slice there are two host transfers: the line facts, which fix the probe set, and
the results. Every copy is a row of one batched forward: ``1 + ceil(L / chunk)``
reconstructions over ``1 + L`` samples, ``L`` the probed lines of the stride grid (a
multi-step sampler costs its NFE per reconstruction; ``validation.loader.chunk_size``
may split a call further).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

__all__ = [
    "REFERENCE_TOLERANCE",
    "LineFacts",
    "SliceSaliency",
    "line_facts",
    "perturb_lines",
    "plan_probes",
    "reference_facts",
    "slice_line_saliency",
]

#: ``forward(y, mask) -> errors``: reconstruct the ``(K, ...)`` copies and score each.
ScoreForward = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class LineFacts:
    """Device tensors read off one slice's mask along the phase-encode dimension."""

    acquired: torch.Tensor  # (N,) float {0, 1}
    line_mask: torch.Tensor  # () bool: constant along every other plane axis


@dataclass(frozen=True)
class SliceSaliency:
    """Device results for one slice: the lines probed and their errors."""

    lines: torch.Tensor  # (L,) long
    acquired: torch.Tensor  # (L,) float {0, 1}
    baseline: torch.Tensor  # () float
    perturbed: torch.Tensor  # (L,) float


def _line_view(values: torch.Tensor, ndim: int, pe_dim: int) -> torch.Tensor:
    """``(K, N)`` per-line values shaped to broadcast along ``pe_dim`` of a ``ndim`` tensor."""
    shape = [values.shape[0]] + [1] * (ndim - 1)
    shape[pe_dim] = values.shape[1]
    return values.reshape(shape)


def line_facts(mask: torch.Tensor, pe_dim: int) -> LineFacts:
    """Acquired flag per line and whether ``mask`` (``(1, ..., H, W)``) is a line mask."""
    if pe_dim not in (-1, -2):
        raise ValueError(f"pe_dim must be -1 or -2, got {pe_dim}.")
    moved = mask.detach().abs().movedim(pe_dim, -1)
    flat = moved.reshape(-1, moved.shape[-1])
    hi, lo = flat.amax(dim=0), flat.amin(dim=0)
    return LineFacts(acquired=(hi > 0).to(torch.float32), line_mask=(hi == lo).all())


def perturb_lines(
    tensor: torch.Tensor,
    replacement: torch.Tensor,
    acquired: torch.Tensor,
    lines: torch.Tensor,
    pe_dim: int,
) -> torch.Tensor:
    """``(K, ...)`` copies of the ``(1, ...)`` ``tensor``, line ``lines[k]`` swapped in copy ``k``.

    The swapped line becomes ``replacement`` on that line where the line is unacquired
    and zero where it is acquired. For a mask pass ``replacement = ones``; for the
    measurement pass the fully sampled k-space.
    """
    n = tensor.shape[pe_dim]
    # A comparison, not F.one_hot: one_hot range-checks its indices, a host sync on CUDA.
    onehot = (torch.arange(n, device=lines.device) == lines[:, None]).to(acquired.dtype)
    e = _line_view(onehot, tensor.ndim, pe_dim)
    fill = _line_view(onehot * (1.0 - acquired), tensor.ndim, pe_dim)
    keep = (1.0 - e).to(tensor.dtype)
    return tensor * keep + replacement * fill.to(replacement.dtype)


def slice_line_saliency(
    forward: ScoreForward,
    *,
    measurement: torch.Tensor,
    full_kspace: torch.Tensor,
    mask: torch.Tensor,
    pe_dim: int,
    stride: int,
    chunk: int,
    facts: LineFacts | None = None,
    lines: torch.Tensor | None = None,
    baseline: torch.Tensor | None = None,
) -> SliceSaliency:
    """Errors of the unperturbed slice and of every probed line, all on the device.

    ``measurement`` and ``full_kspace`` share one ``(1, C, H, W)`` layout (complex, or
    real-stacked with the plane last); ``mask`` broadcasts against it. Lines
    ``0, stride, 2*stride, ...`` are probed unless ``lines`` names them (see
    :func:`plan_probes`), ``chunk`` copies per forward call. A ``baseline`` error
    already computed is reused instead of a forward.
    """
    if measurement.shape != full_kspace.shape:
        raise ValueError(
            f"measurement {tuple(measurement.shape)} and fully sampled k-space "
            f"{tuple(full_kspace.shape)} differ in layout."
        )
    n = measurement.shape[pe_dim]
    if not (mask.is_floating_point() or mask.is_complex()):
        mask = mask.to(torch.float32)
    if mask.shape[pe_dim] != n:
        raise ValueError(
            f"mask extent {mask.shape[pe_dim]} along dim {pe_dim} is not the k-space's {n}."
        )
    facts = line_facts(mask, pe_dim) if facts is None else facts
    if lines is None:
        lines = torch.arange(0, n, max(1, stride), device=measurement.device)
    ones = torch.ones_like(mask)
    if baseline is None:
        baseline = forward(measurement, mask).reshape(-1)[0]
    errors = []
    for start in range(0, lines.numel(), max(1, chunk)):
        part = lines[start : start + chunk]
        y = perturb_lines(measurement, full_kspace, facts.acquired, part, pe_dim)
        m = perturb_lines(mask, ones, facts.acquired, part, pe_dim)
        errors.append(forward(y, m).reshape(-1))
    return SliceSaliency(
        lines=lines,
        acquired=facts.acquired[lines],
        baseline=baseline,
        perturbed=torch.cat(errors) if errors else baseline.new_zeros(0),
    )


def reference_facts(
    measurement: torch.Tensor, reference: torch.Tensor, mask: torch.Tensor, pe_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(support, agreement)`` of the add-one reference against the measurement.

    ``support`` (``(N,)`` float) marks the lines the reference carries; ``agreement``
    (``()`` float) is the relative L2 of ``(y - k) * M`` over ``k * M``: zero when the
    reference is the measurement's own acquisition, and the M4Raw NEX average is not.
    """
    support = line_facts((reference != 0).to(torch.float32), pe_dim).acquired
    diff = ((measurement - reference) * mask).abs().pow(2).sum()
    energy = (reference * mask).abs().pow(2).sum().clamp_min(1e-30)
    return support, (diff / energy).sqrt()


#: Relative L2 above which the reference is not the measurement's own acquisition.
REFERENCE_TOLERANCE = 1e-3


def plan_probes(
    acquired: list[float], support: list[float], stride: int, add_allowed: bool
) -> list[tuple[int, str, str]]:
    """``(line, mode, reason)`` for every line of the stride grid along the PE axis.

    One grid for both modes: an acquired line is dropped; an unacquired one is added
    when the reference carries it and add-one is allowed, else it is skipped with why.
    """
    plan = []
    for line in range(0, len(acquired), max(1, stride)):
        if acquired[line]:
            plan.append((line, "drop", ""))
        elif not add_allowed:
            plan.append((line, "skipped", "addone_reference_mismatch"))
        elif not support[line]:
            plan.append((line, "skipped", "not_in_reference_support"))
        else:
            plan.append((line, "add", ""))
    return plan
