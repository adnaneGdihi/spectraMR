"""The M4Raw target modes and the two decisions the spec and the dataset share."""

from __future__ import annotations

from spectramr.config.schemas.data.repetition_rules import AVERAGING_TARGET_MODES

#: The target is the input repetition itself, fully sampled: pure k-space fill-in with
#: no denoising, so the measured lines of the input equal the target's exactly.
SAME_REPETITION_MODE = "same_repetition"


#: Modes whose two halves come from the input repetition alone, split by
#: ``NoiseToNoiseStrategy``; the loader serves that repetition unsplit. One set, so
#: a guard written for r2r cannot silently miss its sibling.
_SINGLE_REP_SPLIT_MODES: frozenset[str] = frozenset({"r2r", "nullspace_r2r"})


def emits_alternate_input(emit: bool, target_mode: str) -> bool:
    """``input_alt`` is published only where the target averages repetitions (the spec and the shell share it)."""
    return emit and target_mode in AVERAGING_TARGET_MODES


def publishes_noise_covariance(
    publish: bool, target_mode: str, r2r_covariance_source: str, r2r_whitening: str
) -> bool:
    """Every split of a scan-whitened arm, and every split of a self-calibrated R2R arm: the
    strategy splits training items with the scan's ``Sigma_n``, recorrupted validation reads it."""
    if publish:
        return True
    if target_mode == "r2r":
        return r2r_covariance_source == "self_calibrated"
    if target_mode == "nullspace_r2r":
        return r2r_whitening == "self_calibrated"
    return "self_calibrated" in (r2r_covariance_source, r2r_whitening)
