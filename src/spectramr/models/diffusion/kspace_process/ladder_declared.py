"""The declared acceleration ladder: its floor, description and defects."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def min_meaningful_timestep(self) -> int:
    """Lowest timestep that is a real degradation, not the identity.

    SSOT for the training/sampling timestep floor (issue #535). The training
    sampler and the reverse schedule MUST agree on it: the reverse loop
    evaluates its final, decisive step at this timestep, and if training never
    draws it the model's time embedding is extrapolating exactly where it
    matters most.

    Returns 0 when ``R(0) > 1`` (``base_acceleration > 1``, so t=0 still
    undersamples and is worth training), else 1 — at ``R(0) == 1`` the input is
    the fully-sampled target and the task degenerates to the identity, which is
    why t=0 was excluded from training in the first place.

    ``train_identity_rung`` overrides that exclusion. "Degenerates to the
    identity" is a statement about the DEGRADATION (``q_sample`` at t=0 is
    bit-exact ``x_start``), not about the SUPERVISION: an arm whose loss
    target differs from its model input — NEX phase-aligned averaging,
    denoising, cross-contrast translation — has a real fully-sampled task at
    t=0, and excluding it means the reverse schedule's terminal, decisive
    step lands on a timestep the time embedding never saw. Opt in per arm;
    the default stays 1 so the exclusion remains the behaviour for arms
    where t=0 genuinely is a no-op.
    """
    if self.train_identity_rung:
        return 0
    accelerator = self.mask_generator._get_accelerator(self.mask_type)
    return 0 if float(accelerator.get_acceleration_factor(0)) > 1.0 + 1e-6 else 1


def describe_ladder(self, image_shape: tuple[int, int]) -> list[tuple[int, float, float, int]]:
    """Realised acceleration per timestep for a given matrix size.

    Returns ``(t, R_nominal, R_effective, bins_kept)`` per timestep, where
    ``R_effective = total_bins / bins_kept`` — acceleration is one over the
    SAMPLED FRACTION, which is the only definition valid for every mask
    geometry (a line count is meaningful for equispaced/1-D masks but not for
    variable-density or radial patterns, where nearly every row carries some
    sample while the sampled fraction is still 1/R).

    Nominal and realised diverge whenever the always-sampled ACS band consumes
    the budget: at ``center_fraction=0.08`` on a 256 matrix the centre alone is
    8% of k-space, which is the entire budget at R=12.2, so every
    nominally-higher rung realises ~12x.

    Goes straight to the mask generator's fixed-seed path rather than through
    ``q_sample``, which is also the ladder validation reverse-samples (the
    per-sample randomisation of ``enable_dynamic_mask`` applies to training
    only).
    """
    accelerator = self.mask_generator._get_accelerator(self.mask_type)
    h, w = image_shape
    out: list[tuple[int, float, float, int]] = []
    for t in range(self.num_timesteps):
        r_nominal = float(accelerator.get_acceleration_factor(t))
        mask = self.mask_generator.generate_batch_masks(
            batch_size=1,
            timesteps=torch.tensor([t]),
            image_shape=(h, w),
            pattern=self.mask_type,
        )
        m = mask[0, 0].float()
        kept = max(int(m.sum()), 1)
        out.append((t, r_nominal, m.numel() / kept, kept))
    return out


def declared_ladder_defects(
    self,
    image_shape: tuple[int, int],
    tolerance: float = 0.25,
    acquired: Sequence[int] = (),
    support_dim: int | None = None,
) -> list[str]:
    """Defects in an explicitly-declared discrete acceleration ladder.

    Scoped deliberately to ``schedule_type: step`` with an explicit
    ``acceleration_range``. That is the only configuration where "each rung is
    a distinct, realised acceleration" is a well-defined claim — and it is the
    configuration that failed silently in issue #534.

    A *continuous* schedule (linear / power_law) over T timesteps and a finite
    line count must produce duplicate line counts by pigeonhole (T=1000
    timesteps cannot map to 256 distinct masks), so duplicates there are not a
    defect and are not reported.

    Two defects are reported for a discrete ladder:

    * a declared rung whose realised ``R`` differs by more than ``tolerance``
      — the ``val_*_{R}x`` metric column then measures a different
      acceleration than its label claims (nominal 32x realised 12.2x),
    * two declared rungs realising the SAME line count — the ladder has fewer
      rungs than it advertises and a stretch of the timestep axis is
      degenerate, so a timestep-conditioned net spends gradient distinguishing
      physically identical inputs.

    ``acquired`` lists the declared acquired line counts (along ``support_dim``,
    the data's phase-encode axis, else the mask's line axis); the ladder is re-measured on each, over that
    support (:meth:`ladder_over_acquired`), for the same two defects plus a
    top budget below the ACS core and a mask that keeps never-acquired bins.

    Returns an empty list when the ladder is sound or the check does not apply.
    """
    accelerator = self.mask_generator._get_accelerator(self.mask_type).accelerator
    if str(getattr(accelerator, "acceleration_schedule", "")) != "step":
        return []
    if not getattr(accelerator, "_acceleration_range_explicit", False):
        return []
    declared = [float(r) for r in getattr(accelerator, "acceleration_range", [])]
    if len(declared) < 2:
        return []

    ladder = self.describe_ladder(image_shape)
    # One representative timestep per declared rung.
    per_rung: dict[float, tuple[int, float, int]] = {}
    for t, nom, eff, kept in ladder:
        if nom in declared and nom not in per_rung:
            per_rung[nom] = (t, eff, kept)

    defects: list[str] = []

    # A rung realised at NO timestep never enters ``per_rung``, so both checks
    # below would skip it and the gate would report "defects: none" for a
    # ladder that silently drops rungs (issue #1171). The forward index is
    # ``min(int(t/(T-1) * K), K - 1)``, which takes at most ``num_timesteps``
    # distinct values — so declaring MORE rungs than timesteps guarantees some
    # are unreachable. This is the config-time counterpart of the raise in
    # ``KSpaceAccelerator.timestep_for_acceleration``: same declared-vs-realised
    # confusion, caught before launch instead of mid-validation.
    unreachable = [nom for nom in declared if nom not in per_rung]
    if unreachable:
        defects.append(
            f"declared rung(s) R={sorted(unreachable)} are realised at NO "
            f"timestep: acceleration_range has {len(declared)} entries but "
            f"the schedule has only {self.num_timesteps} timesteps to index "
            f"them with, so the step index skips entries. Declare at most one "
            f"rung per timestep."
        )
    for nom in sorted(per_rung):
        t, eff, _ = per_rung[nom]
        if nom > 1.0 and abs(eff - nom) / nom > tolerance:
            defects.append(
                f"declared rung R={nom:g} realises R={eff:.2f} at t={t} "
                f"(off by {abs(eff - nom) / nom:.0%} > {tolerance:.0%})"
            )
    by_lines: dict[int, list[float]] = {}
    for nom, (_, _, kept) in per_rung.items():
        by_lines.setdefault(kept, []).append(nom)
    for lines, rungs in sorted(by_lines.items()):
        if len(rungs) > 1:
            defects.append(
                f"declared rungs R={sorted(rungs)} all realise the same "
                f"{lines}-bin mask ({lines} of {image_shape[0] * image_shape[1]} bins)"
            )
    dim = support_dim if support_dim is not None else self.line_dim
    if acquired and dim is None:
        defects.append(
            "data.acquisition.acquired_pe_lines is declared without a phase_encode_axis "
            "to place it on, so the ladder cannot be measured over the acquired support"
        )
        return defects
    for count in sorted({int(c) for c in acquired}):
        defects += self._acquired_ladder_defects(image_shape, count, dim, per_rung, tolerance)
    return defects


def assert_ladder_realisable(self, image_shape: tuple[int, int], tolerance: float = 0.25) -> None:
    """Raise when an explicitly-declared acceleration rung is unrealisable.

    See :meth:`declared_ladder_defects` for the scope and rationale.

    NOT called from ``q_sample``: 62 of the 66 discrete-ladder arms in the
    corpus are defective today (issue #534 and its follow-up), so raising
    mid-run would take them all offline at once. The corpus is instead
    ratcheted pre-launch by
    ``scripts/ci/check_acceleration_ladder_realisable.py``, which carries a
    baseline of the known-defective arms so new ones cannot be added. Call
    this directly from a test or a probe when you want the hard assertion.
    """
    parts = self.declared_ladder_defects(image_shape, tolerance=tolerance)
    if not parts:
        return
    raise ValueError(
        "Acceleration ladder is not realisable at "
        f"{image_shape[0]}x{image_shape[1]}: "
        + " | ".join(parts)
        + f". The always-sampled ACS band (center_fraction="
        f"{self.center_fraction:g}, min_center_fraction="
        f"{self.min_center_fraction:g}) consumes the line budget. Lower "
        "acceleration.min_center_fraction so the ACS shrinks with R, or "
        "truncate acceleration.acceleration_range to the rungs that are "
        "actually reachable (issue #534)."
    )
