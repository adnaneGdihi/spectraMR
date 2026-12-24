"""M4Raw facts and naming rules shared by the loaders: contrast indices, repetition counts per
contrast, the option vocabularies the dataset validates, and the contrast-keyword parse."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr.data.index.m4raw_identity import M4RAW_CONTRASTS

# ---------------------------------------------------------------------------
# Contrast mapping (keyword → integer class index)
# ---------------------------------------------------------------------------
CONTRAST_MAP: dict[str, int] = {
    "T1": 0,
    "T2": 1,
    "FLAIR": 2,
    "PD": 3,
}

# Valid coil-processing modes. NN#3 / pitfall #9: an unrecognised mode string
# (e.g. 'rss_kspace', 'magnitude', 'RSS') must raise at __init__ time, never
# silently fall through to RSS-combine. Module-level for pickle/multiprocessing
# worker safety.
_VALID_COIL_MODES: frozenset[str] = frozenset({"none", "rss", "svd", "flatten"})

#: How the cross-contrast route hands the source contrast to the model.
#: ``stacked`` concatenates it onto the target along the channel axis;
#: ``separate`` serves the target alone and the source as ``kspace_source``,
#: so nothing downstream can degrade, overwrite or score the source (#2452).
#: ``target_only`` serves the same target and drops the source: the no-prior
#: control, on exactly the treated arm's pairs, targets and normalization.
VALID_SOURCE_LAYOUTS: frozenset[str] = frozenset({"stacked", "separate", "target_only"})

# Recognized but NOT acted on by this path: only ``rss`` is applied downstream
# (``__getitem__``), so ``svd`` would silently pass raw multi-coil k-space through
# uncompressed (facade, CLAUDE.md pitfall #16 / #15b). SVD virtual-coil
# compression is wired only on the UniversalMRIDataset path. ``flatten`` is a
# no-op alias of ``none`` here (coils are interleaved to real/imag channels
# either way), so it stays accepted.
_UNIMPLEMENTED_COIL_MODES: frozenset[str] = frozenset({"svd"})


#: The subject key holding the repetition stack: slot 0 is the served input,
#: slots 1.. the repetitions (or the split's target half) a pairing draws from.
REPETITION_STACK_KEY = "kspace_reps"


#: Where r2r draws its Sigma_n. 'committed' is the matrix measured on one M4Raw
#: study series; 'self_calibrated' fits one per scan from its own coil null
#: space, which needs no second repetition and so costs the arm no excitation.
_VALID_R2R_COVARIANCE_SOURCES: frozenset[str] = frozenset({"committed", "self_calibrated"})

#: ``rep_pair`` needs one input repetition and one other; the averaged modes need
#: two others so leave-one-out still averages (``_MIN_REPS_FOR_LOO``).
_MIN_REPS_FOR_REP_PAIR: int = 2


def _min_reps_for_leave_one_out(mode: str) -> int:
    """How many repetitions a group needs before the input can be left out."""
    return _MIN_REPS_FOR_REP_PAIR if mode == "rep_pair" else _MIN_REPS_FOR_LOO


#: Minimum repetitions for a leave-one-out NEX target to mean anything. Excluding
#: the input rep from 2 leaves a *single* noisy rep, which is not an average and
#: carries no sqrt(N) gain — so LOO must decline rather than silently substitute
#: a worse reference (#695).
#:
#: Named because it partitions M4Raw by contrast: with 3 reps for T1/T2 and 2 for
#: FLAIR (#1172), LOO is available for T1/T2 and **structurally impossible** for
#: FLAIR. That is not a configuration choice an arm can make — a FLAIR target
#: always contains the input rep's own noise at 1/N.
_MIN_REPS_FOR_LOO: int = 3

#: What a group with fewer than ``_MIN_REPS_FOR_LOO`` repetitions does when the
#: arm asked for a leave-one-out target. ``error`` refuses at construction, so a
#: 2-rep contrast (M4Raw FLAIR) can never silently grade against the correlated
#: all-reps reference inside a leave-one-out run (#695). ``all_reps`` accepts the
#: all-reps average for those groups as a DECLARED choice and logs it once.
_VALID_NEX_FALLBACKS: frozenset[str] = frozenset({"error", "all_reps"})

#: Default contrast on the *source* side of a federated pair.
#: :meth:`M4RawRepetitionDataset._build_federated_pairs` skips any patient
#: without the source and pairs it against every other (or every declared)
#: contrast. Stamped onto the record so :meth:`_index_stats` can attribute a
#: file to a contrast by *reading* the record, rather than re-deriving it from
#: the filename -- which would be a third copy of the ``stem.split("_")``
#: convention already spelled in ``_build_index`` and ``_build_federated_pairs``.
_FEDERATED_SOURCE_CONTRAST: str = "T1"


#: The validation-only keys of ``emit_heldout_repetitions``: ``heldout_a`` is the last
#: repetition other than the input, ``heldout_b`` the first (on a 3-repetition group with
#: input 0 that is rep 2 and rep 1, so under ``rep_pair`` heldout_b is the target and the
#: slope, which reads heldout_a alone, stays free of the selector's reference). A group with
#: two repetitions has no ``heldout_b``: it is zero-filled so batches collate, and
#: ``heldout_b_present`` says so per sample.
HELDOUT_KEYS: tuple[str, str] = ("heldout_a", "heldout_b")
HELDOUT_PRESENT_KEY = "heldout_b_present"

#: ``val_target_mode: all_other_reps``: with the input at repetition 0, ``target`` is
#: repetition 1 and ``target_alt`` repetition 2 (``heldout_b`` and ``heldout_a`` exactly).
#: A two-repetition group zero-fills ``target_alt`` and sets ``target_alt_present`` False.
TARGET_ALT_KEY = "target_alt"
TARGET_ALT_PRESENT_KEY = "target_alt_present"


def _validate_federated_contrasts(
    source: str, targets: Sequence[str] | None, single_contrast: bool
) -> tuple[str, frozenset[str] | None]:
    """Normalise and check the cross-contrast pairing; raise on anything unread or unknown."""
    source = str(source).upper()
    target_set = None if targets is None else frozenset(str(t).upper() for t in targets)
    if single_contrast and (source != _FEDERATED_SOURCE_CONTRAST or target_set is not None):
        raise ValueError(
            "[M4Raw] source_contrast/target_contrasts choose the cross-contrast "
            "pairing; single_contrast=True pairs nothing."
        )
    unknown = sorted(({source} | (target_set or set())) - M4RAW_CONTRASTS)
    if unknown:
        raise ValueError(
            f"[M4Raw] Unknown contrast(s) {unknown}; M4Raw ships {sorted(M4RAW_CONTRASTS)}."
        )
    if target_set is not None and (not target_set or source in target_set):
        raise ValueError(
            f"[M4Raw] target_contrasts={sorted(target_set)} must be non-empty and "
            f"exclude the source contrast {source!r}."
        )
    return source, target_set


def contrast_index_for_filename(filename: str) -> int | None:
    """Index of the contrast keyword (T1/T2/FLAIR/PD) found in *filename*, else ``None``."""
    name_upper = filename.upper()
    for key, idx in CONTRAST_MAP.items():
        if key in name_upper:
            return idx
    return None


def _extract_contrast_idx(filename: str) -> int:
    """Return integer contrast index by keyword search in *filename*.

    Args:
        filename: Bare filename (no directory), e.g. ``m4raw_T1_rep001.h5``.

    Returns:
        Integer in ``[0, len(CONTRAST_MAP))``.

    Raises:
        ValueError: no contrast keyword in ``filename``; a guess would mislabel the scan.
    """
    found = contrast_index_for_filename(filename)
    if found is None:
        raise ValueError(
            f"[M4Raw] No contrast keyword ({'/'.join(CONTRAST_MAP)}) in {filename!r}; "
            "an M4Raw file names its contrast, and a guess would mislabel the scan."
        )
    return found
