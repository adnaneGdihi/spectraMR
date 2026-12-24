"""Construction-time refusals of the M4Raw repetition dataset: the coil-map source, groups too short
for leave-one-out or an alternate repetition, held-out repetitions, and the leave-one-out note."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from spectramr.data.m4raw.coil_map_recipe import DEFAULT_RECIPE
from spectramr.data.m4raw.constants import (
    _FEDERATED_SOURCE_CONTRAST,
    _min_reps_for_leave_one_out,
)
from spectramr.data.plane_spec.m4raw_modes import (
    _SINGLE_REP_SPLIT_MODES,
    SAME_REPETITION_MODE,
    emits_alternate_input,
    publishes_noise_covariance,
)

logger = logging.getLogger(__name__)


class M4RawRefusals:
    """Refusals and notes over the options and the groups."""

    @staticmethod
    def _coil_map_source(
        root: str | Path | None,
        missing: str,
        coil_mode: str,
        single_contrast: bool,
        *,
        recipe: str = DEFAULT_RECIPE,
        acs_size: int | None = None,
    ) -> Any:
        """The precomputed-map source, or ``None``; refuses the routes that cannot use one.

        The calibration is the per-scan default the loader would estimate with,
        with ``acs_size`` replacing its ACS width when declared, so a file written
        with any other ACS/kernel/threshold or recipe raises at load.
        """
        from spectramr.data.m4raw.coil_map_recipe import check_recipe
        from spectramr.data.m4raw.coil_map_source import (
            VALID_MISSING_POLICIES,
            CoilMapSource,
        )

        if missing not in VALID_MISSING_POLICIES:
            raise ValueError(
                f"[M4Raw] Unknown coil_maps_missing: {missing!r}. "
                f"Valid: {sorted(VALID_MISSING_POLICIES)}."
            )
        check_recipe(recipe)
        if root is None:
            return None
        if coil_mode != "none":
            raise ValueError(
                "[M4Raw] coil_maps_root publishes maps of the PHYSICAL coils and needs "
                f"coil_processing_mode='none', got {coil_mode!r}."
            )
        if not single_contrast:
            raise ValueError(
                "[M4Raw] coil_maps_root is implemented on the single-contrast route "
                "only; the cross-contrast input stacks two contrasts' coils."
            )
        return CoilMapSource.declared(root, missing, recipe=recipe, acs_size=acs_size)

    def _refuse_undersized_loo_groups(self) -> None:
        """Refuse a leave-one-out run whose groups cannot all honour it.

        Both routes apply leave-one-out: in cross-contrast mode each side's input is
        repetition 0 of that side's own group, so every source and target group is
        checked. With ``nex_fallback='all_reps'`` the short groups are served with
        the correlated all-reps average and ``_note_loo_declined`` reports it once
        per rep count at load time.
        """
        if not (self.use_repetitions and self.nex_target_exclude_input):
            return
        if self.target_mode in _SINGLE_REP_SPLIT_MODES or self.target_mode == SAME_REPETITION_MODE:
            # These build both halves from the input repetition alone -- they
            # never average, so they never leave anything out and a 1-rep group
            # is the POINT of the mode. `nex_target_exclude_input` still arrives
            # True because it is ONE config knob shared by both splits, and the
            # VALIDATION dataset (built with `data.val_target_mode`) needs it.
            return
        if self.nex_fallback != "error" and self.target_mode != "rep_pair":
            return
        short: dict[str, int] = {}
        min_reps = _min_reps_for_leave_one_out(self.target_mode)
        for group in self._groups:
            sides = (
                [(group.get("paths"), group.get("contrast"))]
                if self.single_contrast
                else [
                    (group.get("source"), group.get("source_contrast", _FEDERATED_SOURCE_CONTRAST)),
                    (group.get("target"), group.get("target_contrast")),
                ]
            )
            for paths, contrast in sides:
                if len(paths or []) < min_reps:
                    label = str(contrast or "UNKNOWN")
                    short[label] = short.get(label, 0) + 1
        if not short:
            return
        detail = ", ".join(f"{label}: {count} group(s)" for label, count in sorted(short.items()))
        raise ValueError(
            "[M4Raw] nex_target_exclude_input=True (leave-one-out NEX target) but "
            f"{sum(short.values())} group(s) have fewer than {min_reps} "
            f"repetitions ({detail}). Leave-one-out would leave a single noisy rep "
            "there, and the all-reps average is a DIFFERENT reference (the input's "
            "own noise sits in it at 1/N), so serving it silently would mix two "
            "references into one metric (#695). Declare data.nex_fallback: all_reps "
            "to accept that for the short contrasts, or exclude them via "
            "data.pairing.contrasts."
        )

    def _publishes_noise_covariance(self) -> bool:
        """Every split of a scan-whitened arm, or an averaging split of a self-calibrated R2R arm.

        ``coil_whitening`` reads the published ``noise_covariance`` on both splits. On the
        validation split of a self-calibrated ``r2r``/``nullspace_r2r`` arm,
        ``validation.scoring.recorrupted_inference`` reads it. One read per group per
        worker, cached.
        """
        return publishes_noise_covariance(
            self.publish_noise_covariance,
            self.target_mode,
            self.r2r_covariance_source,
            self.r2r_whitening,
        )

    def _emits_alternate_input(self) -> bool:
        """``input_alt`` is published only where the target averages repetitions."""
        return emits_alternate_input(self.emit_alternate_input, self.target_mode)

    def _refuse_groups_without_an_alternate(self) -> None:
        """Every group this dataset serves ``input_alt`` from needs a repetition 1."""
        if not self._emits_alternate_input():
            return
        if not self.single_contrast:
            raise ValueError(
                "[M4Raw] emit_alternate_input is implemented on the single-contrast "
                "route only; the cross-contrast input is a different contrast's "
                "repetition and has no alternate to publish."
            )
        short = sum(1 for group in self._groups if len(group.get("paths") or []) < 2)
        if short:
            raise ValueError(
                f"[M4Raw] emit_alternate_input needs >= 2 repetitions per group, but "
                f"{short} group(s) have fewer. Exclude them via data.pairing.contrasts "
                "or drop the knob."
            )

    def _refuse_heldout_repetitions(self) -> None:
        """Every case where a held-out repetition would not be independent of the input."""
        if not self.emit_heldout_repetitions:
            return
        refused = {
            "use_repetitions=False loads only the first repetition": not self.use_repetitions,
            "the cross-contrast route has no repetitions of the input's contrast": not self.single_contrast,
            f"target_mode={self.target_mode!r} splits the input repetition": (
                self.target_mode in _SINGLE_REP_SPLIT_MODES
            ),
            "an n2n pairing serves a repetition stack, not a target": self.n2n_pairing is not None,
            "an RSS combine breaks E<y_a, y_b> = P(x)": self.coil_processing_mode == "rss",
        }
        reasons = [reason for reason, hit in refused.items() if hit]
        if reasons:
            raise ValueError(f"[M4Raw] emit_heldout_repetitions refused: {'; '.join(reasons)}.")
        counts = [len(group.get("paths") or []) for group in self._groups]
        if any(n < 2 for n in counts):
            raise ValueError(
                "[M4Raw] emit_heldout_repetitions needs >= 2 repetitions per group (one is "
                "the input); exclude the short groups via data.pairing.contrasts."
            )
        short = sum(1 for n in counts if n == 2)
        if short:
            logger.info(
                "[M4Raw] %d of %d group(s) have 2 repetitions: their heldout_b is zero-filled "
                "with heldout_b_present False, so the two-repetition judges pool the others.",
                short,
                len(counts),
            )

    def _note_loo_declined(self, n_reps: int) -> None:
        """Report that the leave-one-out NEX gate declined, once per rep count.

        The arm asked for an unbiased (leave-one-out) target and is getting the
        all-reps average instead, so its input's own noise sits inside its
        target at amplitude 1/N. That changes the reference PSNR/SSIM grade
        against, which is exactly the comparison `.claude/rules/data.md` says to
        flip cohort-wide rather than per-arm. Declining silently made the
        substitution invisible in every log (#695).
        """
        if n_reps in self._loo_declined_reported:
            return
        self._loo_declined_reported.add(n_reps)
        logger.warning(
            "[M4Raw] nex_target_exclude_input=True but this group has %d "
            "repetition(s); leave-one-out needs >=3 (it would leave a single "
            "noisy rep). Falling back to the all-reps average for these "
            "samples: their target is NOT unbiased and is not comparable to "
            "the >=3-rep samples in the same run.",
            n_reps,
        )
