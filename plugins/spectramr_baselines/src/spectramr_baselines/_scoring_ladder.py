"""The cohort's mask process, the rung each level is scored at, and where the masks come from.

Validation masks are the process's fixed-seed cascade (``rung_mask``); training masks are
its dynamic per-sample draw (``q_sample`` in train mode), as the cohort trains. Under
``support: band`` both count their lines over the sample's acquired phase-encode support,
which the DATASET measures on the multicoil k-space before combining coils and publishes as
:data:`~spectramr.data.acquired_support.ACQUIRED_SUPPORT_KEY`; nothing here infers it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch

from spectramr.config.schemas.training.scoring_ladder import ScoringLadderConfigSchema
from spectramr.core.cascade_levels import resolve_cascade_levels
from spectramr.data.acquired_support import read_acquired_support
from spectramr.models.diffusion.acquired_line_budget import check_declared_lines, lines_to_plane
from spectramr.models.diffusion.cold_rung import (
    Rung,
    RungStatus,
    rung_for_acceleration,
    rung_mask,
    schedule_accelerator,
)
from spectramr.models.diffusion.forward_process_registry import build_forward_process
from spectramr.models.diffusion.kspace_process import resolve_undersampling_kwargs

__all__ = ["LADDER_KEY", "ScoringLadder", "ScoringLadderConfigSchema", "build_scoring_ladder"]

LADDER_KEY = "training.scoring_ladder"


@dataclass(frozen=True)
class ScoringLadder:
    """The cohort mask process and the rung each validation level is scored at."""

    process: Any
    accelerator: Any
    timesteps: int
    #: ``resolve_cascade_levels`` verbatim: an int renders ``_2x``, as the cohort's keys.
    levels: tuple[int | float, ...]
    rungs: tuple[Rung, ...]
    support: str
    acquired_pe_lines: int | dict[str, int] | str

    def rung(self, level: float) -> Rung:
        """The usable rung for ``level``; any other status raises with the level named."""
        rung = rung_for_acceleration(self.accelerator, level, self.timesteps)
        if rung.status is not RungStatus.OK:
            raise ValueError(
                f"Cohort level R={level} names no usable rung of {LADDER_KEY} "
                f"({rung.status.value}); a baseline scored on fewer levels than the cohort "
                "cannot be compared with it."
            )
        return rung

    def acquired(
        self,
        kspace: torch.Tensor,
        batch_data: Any,
        *,
        ids: Sequence[str] | None = None,
        contrasts: Sequence[str] | None = None,
    ) -> torch.Tensor | None:
        """``[B, N]`` acquired lines from the batch field; ``None`` under ``support: full``.

        With ``ids`` the support is checked (one host read): no row may be empty and each
        row's count must equal the declared ``acquired_pe_lines`` for its contrast, the
        cohort's ``check_declared_lines``. Every M4Raw subject that carries the field also
        carries ``contrast``, on the training queue and the validation loader alike.

        Raises:
            ValueError: the field is absent, misaligned or not binary, a row is empty, a
                count disagrees with the declaration, or a per-contrast declaration meets a
                batch without contrast names.
        """
        if self.support == "full":
            return None
        line_dim = int(self.process.line_dim)
        support = read_acquired_support(
            batch_data,
            kspace.shape[0],
            kspace.shape[line_dim],
            line_dim,
            check_values=ids is not None,
        )
        if ids is not None:
            counts = support.sum(-1).tolist()
            empty = [ids[r] for r, c in enumerate(counts) if c == 0]
            if empty:
                raise ValueError(
                    f"No acquired phase-encode line in sample(s) {empty}: an all-zero slice "
                    "has nothing to measure, so no rung of the cohort ladder exists for it."
                )
            try:
                check_declared_lines(self.acquired_pe_lines, support, contrasts)
            except ValueError as exc:
                raise ValueError(f"{exc} Samples: {list(ids)}.") from exc
        return support.to(kspace.device, non_blocking=True)

    def masks(
        self, kspace: torch.Tensor, acquired: torch.Tensor | None, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """``[B, 1, H, W]`` fixed-cascade rung masks at per-sample ``timesteps`` (validation)."""
        return rung_mask(self.process, timesteps.to(kspace.device), kspace, acquired).to(
            kspace.device
        )

    def training_masks(
        self, kspace: torch.Tensor, acquired: torch.Tensor | None, timesteps: torch.Tensor
    ) -> torch.Tensor:
        """``[B, 1, H, W]`` fresh per-sample draws at ``timesteps``, the cohort's training masks.

        The process's own ``q_sample`` in train mode draws them (``enable_dynamic_mask``),
        each seeded by a key of (mask seed, step, rank, sample), over the acquired lines it finds
        as exact zeros;
        it is handed the support plane, so those zeros are the field's.
        """
        b, h, w = kspace.shape[0], kspace.shape[-2], kspace.shape[-1]
        if acquired is None:
            plane = torch.ones(b, 1, h, w, device=kspace.device)
        else:
            plane = lines_to_plane(acquired, (h, w), int(self.process.line_dim))
        self.process.train()
        _, masks = self.process.q_sample(plane, timesteps)
        return masks.to(kspace.device)

    def record(self) -> str:
        """One line for the run log: levels, rungs and what they realise."""
        return f"support={self.support}; " + ", ".join(
            f"R={level} -> t={r.timestep}/{self.timesteps} (R_realised={r.realized:g})"
            for level, r in zip(self.levels, self.rungs, strict=True)
        )


def build_scoring_ladder(config: Any, device: torch.device | str | None) -> ScoringLadder:
    """Build the cohort's mask process from ``training.scoring_ladder``, the way its generator does.

    Raises:
        TypeError: the declaration did not come through the settings schema.
        ValueError: the declaration is missing, ``data.acquisition`` is not
            declared, the support contradicts it, the ladder is not a line mask, or a
            level names no usable rung.
    """
    declared = config.training.scoring_ladder
    if declared is None:
        raise ValueError(
            f"{LADDER_KEY} is required: `undersampling` and `timesteps` copied from the cohort "
            "reference arm (its `undersampling:` block and `model.model_kwargs.timesteps`), "
            "and `support`."
        )
    if not isinstance(declared, ScoringLadderConfigSchema):
        raise TypeError(
            f"{LADDER_KEY} must arrive validated by the settings schema, got "
            f"{type(declared).__name__}."
        )
    timesteps, support = declared.timesteps, declared.support
    acquisition = getattr(config.data, "acquisition", None)
    if acquisition is None:
        raise ValueError(
            "data.acquisition is required to score on the cohort ladder: its "
            "phase_encode_axis orients the line masks."
        )
    if support == "band" and acquisition.acquired_pe_lines == "measured":
        raise ValueError(
            f"{LADDER_KEY}.support: band checks the batch's measured support against declared "
            "data.acquisition.acquired_pe_lines, and 'measured' declares none. Declare the "
            "counts, or declare support: full for fully sampled data."
        )
    process = build_forward_process(
        "cartesian_mask",
        num_timesteps=timesteps,
        device=device,
        **resolve_undersampling_kwargs(
            declared.undersampling, None, phase_encode_axis=acquisition.phase_encode_axis
        ),
    )
    if process.line_dim is None:
        raise ValueError(f"{LADDER_KEY}.undersampling must name a line mask; the cohort's is.")
    ladder = ScoringLadder(
        process=process,
        accelerator=schedule_accelerator(process),
        timesteps=timesteps,
        levels=(),
        rungs=(),
        support=support,
        acquired_pe_lines=acquisition.acquired_pe_lines,
    )
    levels = resolve_cascade_levels(config.validation)
    return replace(ladder, levels=levels, rungs=tuple(ladder.rung(level) for level in levels))
