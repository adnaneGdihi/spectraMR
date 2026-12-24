"""Pre-training audits of the forward process: leaks, inert rungs, energy, certification."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from torch import Tensor

logger = logging.getLogger(__name__)


def mask_scope(self) -> dict[str, Any]:
    """Which masks the nesting flag and the seed govern, as applied (#1240).

    Both act on the fixed-seed cascade that validation, predict and the reverse
    loops read. Under ``enable_dynamic_mask`` each training sample draws with a
    fresh seed and without enforcement, so neither reaches the training masks.
    """
    dynamic = bool(self.enable_dynamic_mask)
    return {
        "training_masks": "per_sample_draw" if dynamic else "fixed_cascade",
        "enforce_nested": {
            "fixed_cascade": bool(self.enforce_nested),
            "training": False if dynamic else bool(self.enforce_nested),
        },
        "mask_seed": {
            "fixed_cascade": self.seed,
            "training": "per_sample_keyed_seed_step_rank_sample" if dynamic else self.seed,
        },
    }


def check_line_axis(self, kspace: Tensor, split: str) -> dict[str, Any]:
    """Gate the mask's line axis against the first ``split`` batch, once per split.

    ``kspace`` is the clean batch with the plane last (``[..., H, W]``). The
    mask is read at the sparsest rung, where its line structure is plainest.
    The verdict is kept in :attr:`line_axis_gate` for the snapshot
    provenance; a later call for the same split returns it without
    touching the data, so the per-step cost is one dict lookup.

    Raises:
        LineAxisMismatchError: the data's never-acquired lines and the
            mask's lines lie on different axes (#2160).
    """
    recorded = self.line_axis_gate.get(split)
    if recorded is not None:
        return recorded
    from spectramr.infrastructure.physics.line_axis_gate import check_line_axis

    shape = (int(kspace.shape[-2]), int(kspace.shape[-1]))
    mask = self.mask_at(self.num_timesteps - 1, shape)
    record = check_line_axis(kspace, mask.to(kspace.device), split=split)
    record["mask_direction"] = self.mask_direction
    record["declared_phase_encode_axis"] = self.phase_encode_axis
    self.line_axis_gate[split] = record
    logger.info("[LineAxisGate] %s", record)
    return record


def _cascade_masks(self, image_shape: tuple[int, int], *, raw: bool = False):
    """Yield ``(t, kept)`` boolean masks along the fixed-seed cascade.

    Same path as :meth:`describe_ladder` — the fixed-seed generator, never
    ``q_sample`` — so the audits below certify the cascade that validation
    and the ladder gate actually see (``enable_dynamic_mask`` randomisation
    applies to training draws only).

    With ``raw=True`` nesting enforcement is suspended for the duration, so the
    caller sees the FAMILY's intrinsic cascade rather than the enforced one.
    Without it every ``enforce_nested`` arm certifies leak-free by construction
    and the audit cannot tell a family that nests on its own from one that only
    nests because the cumulative intersection deleted the offending bins — a
    distinction that matters, because the intersection pays for nesting in
    sampling budget. Restored in ``finally`` the same way
    ``_generate_batch_masks_dynamic`` restores it.
    """
    h, w = image_shape
    accelerator = self.mask_generator._get_accelerator(self.mask_type)
    original_enforce = getattr(accelerator, "enforce_nested", False)
    try:
        if raw:
            accelerator.enforce_nested = False
        for t in range(self.num_timesteps):
            yield t, self.mask_at(t, (h, w))
    finally:
        accelerator.enforce_nested = original_enforce


def nesting_leak_report(self, image_shape: tuple[int, int], *, raw: bool = False) -> list[dict]:
    """C1 leak audit: k-space bins re-introduced after being removed.

    Cold diffusion's reverse theory assumes the cocycle
    ``D_t = D_{s->t} o D_s``, which for masking degradation holds **iff**
    the kept-sets are nested: ``K_T ⊆ ... ⊆ K_0``. A *re-introduced* bin —
    absent at some earlier (less degraded) level ``s`` but present again at
    ``t > s`` — is a leak: the level-``t`` state carries content the chain
    already declared unmeasured, per-level data consistency no longer
    composes, and the schedule forces a fabrication floor of its own on top
    of the measurement's.

    Returns one dict per leaking level ``t``:

    * ``t`` — the level at which previously-removed bins reappear,
    * ``reintroduced_bins`` — how many bins at ``t`` were removed at ANY
      earlier level (running-union check, so a leak against a non-adjacent
      level is still caught),
    * ``consecutive_bins`` — the subset violating adjacency
      (``K_t ⊄ K_{t-1}``) directly,
    * ``leak_fraction`` — ``reintroduced_bins`` over the bins kept at ``t``.

    Empty list ⇔ the cascade is leak-free (chain-nested). With
    ``enforce_nested=True`` this is guaranteed by construction; the audit
    is the *witness* that the guarantee actually held at this matrix size.

    Args:
        image_shape: ``(H, W)`` to build the cascade at.
        raw: Suspend nesting enforcement and report the FAMILY's own cascade.
            The default (``False``) answers "is what validation sees nested?";
            ``raw=True`` answers "would it still be nested without the
            intersection?". For the 41 ``enforce_nested`` arms in
            ``kspace_filling`` both answers are currently "yes" and the enforced
            masks are bit-identical to the raw ones — but that is a measured
            property of those families, not something the default report can
            distinguish, which is why the raw leg exists.
    """
    report: list[dict] = []
    removed_so_far: Tensor | None = None
    prev: Tensor | None = None
    for t, kept in self._cascade_masks(image_shape, raw=raw):
        if removed_so_far is None:
            removed_so_far = ~kept
        else:
            reintroduced = kept & removed_so_far
            n = int(reintroduced.sum())
            if n:
                assert prev is not None
                report.append(
                    {
                        "t": t,
                        "reintroduced_bins": n,
                        "consecutive_bins": int((kept & ~prev).sum()),
                        "leak_fraction": n / max(int(kept.sum()), 1),
                    }
                )
            removed_so_far = removed_so_far | ~kept
        prev = kept
    return report


def inert_step_report(self, image_shape: tuple[int, int]) -> list[int]:
    """Levels whose forward step changes nothing: ``K_t == K_{t-1}``.

    An inert level removes no line (and re-introduces none), so a
    timestep-conditioned network spends capacity distinguishing physically
    identical inputs, and the reverse chain schedules a step with nothing
    to reveal (issue #535's forward-side counterpart; the reverse-side
    predicate is ``reveal_plan.RevealPlan.active``).

    Continuous schedules over many timesteps necessarily contain inert
    runs by pigeonhole (T=1000 into 256 line counts), so treat this as a
    WARNING-grade diagnostic there and as a real defect only for discrete
    ladders — same scoping logic as :meth:`declared_ladder_defects`.
    """
    inert: list[int] = []
    prev: Tensor | None = None
    for t, kept in self._cascade_masks(image_shape):
        if prev is not None and bool((kept == prev).all()):
            inert.append(t)
        prev = kept
    return inert


def removed_line_energy_stats(
    self,
    image_shape: tuple[int, int],
    batch: Tensor,
    *,
    domain: str = "image",
) -> list[dict]:
    """C4 allocation audit: per-level energy of the removed k-space bins.

    The papers' per-level ambiguity bound requires each level's removed
    content (its step budget ``delta_t``) to stay small and to be spread
    across levels — dumping the low-frequency band into one level makes
    that level's fibre radius exceed its budget and the level untrainable.
    The computable proxy certified here: the share of clean-data k-space
    energy carried by each level's removed bins.

    Args:
        image_shape: ``(H, W)`` matrix size to audit at.
        batch: Clean data batch. ``domain="image"`` (default) treats it as
            a spatial-domain batch ``[B, C, H, W]`` and transforms via the
            ``fft_ops`` SSOT; ``domain="kspace"`` uses it directly.
            Anything else raises — no silent reinterpretation.

    Returns one dict per level ``t >= 1``: ``t``, ``bins_removed``
    (``K_{t-1} \\ K_t``), ``energy_fraction`` (of total clean energy) and
    ``share`` (of all removed energy). Shares sum to 1 whenever any energy
    is removed.
    """
    from spectramr.infrastructure.physics.fft_ops import fft2c

    if domain == "image":
        img = batch if torch.is_complex(batch) else batch.to(torch.complex64)
        k = fft2c(img)
    elif domain == "kspace":
        k = batch if torch.is_complex(batch) else batch.to(torch.complex64)
    else:
        raise ValueError(f"domain must be 'image' or 'kspace', got {domain!r}")
    if k.shape[-2:] != tuple(image_shape):
        raise ValueError(
            f"batch spatial shape {tuple(k.shape[-2:])} does not match "
            f"image_shape {tuple(image_shape)}; the audit would measure a "
            "different k-space geometry than the cascade generates."
        )
    # Mean energy per bin over batch and channels -> [H, W].
    energy = (k.real**2 + k.imag**2).mean(dim=tuple(range(k.dim() - 2)))
    total = float(energy.sum().clamp_min(1e-12))

    per_level: list[dict] = []
    prev: Tensor | None = None
    for t, kept in self._cascade_masks(image_shape):
        if prev is not None:
            removed = prev & ~kept
            frac = float(energy[removed].sum()) / total
            per_level.append(
                {
                    "t": t,
                    "bins_removed": int(removed.sum()),
                    "energy_fraction": frac,
                }
            )
        prev = kept
    removed_total = sum(s["energy_fraction"] for s in per_level)
    for s in per_level:
        s["share"] = s["energy_fraction"] / removed_total if removed_total > 0 else 0.0
    return per_level


def schedule_certification_report(
    self,
    image_shape: tuple[int, int],
    batch: Tensor | None = None,
    *,
    max_level_share: float = 0.5,
    domain: str = "image",
) -> dict:
    """Combined pre-training schedule certification (C1 + inert + C4).

    Bundles :meth:`nesting_leak_report`, :meth:`inert_step_report` and —
    when a clean ``batch`` is supplied — :meth:`removed_line_energy_stats`
    into one report with explicit verdicts. Deliberately separate from
    :meth:`declared_ladder_defects` (whose exact output strings the CI
    ratchet ``scripts/ci/check_acceleration_ladder_realisable.py``
    baselines): this report is additive and may grow fields freely.

    ``allocation.ok`` checks that no single level carries more than
    ``max_level_share`` of all removed energy — the computable C4 proxy
    ("spread the low-frequency lines across levels").
    """
    leaks = self.nesting_leak_report(image_shape)
    inert = self.inert_step_report(image_shape)
    out: dict = {
        "leak_free": not leaks,
        "leaks": leaks,
        "inert_steps": inert,
        "allocation": None,
    }
    if batch is not None:
        per_level = self.removed_line_energy_stats(image_shape, batch, domain=domain)
        top = max(per_level, key=lambda s: s["share"], default=None)
        out["allocation"] = {
            "per_level": per_level,
            "max_level_share": top["share"] if top else 0.0,
            "argmax_level": top["t"] if top else None,
            "threshold": max_level_share,
            "ok": (top["share"] <= max_level_share) if top else True,
        }
    return out
