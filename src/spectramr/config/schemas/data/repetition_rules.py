"""Repetition and pairing rules of DataConfigSchema, as pure functions over the model."""

from typing import TYPE_CHECKING

from spectramr.config.schemas.loader import served_coil_mode

if TYPE_CHECKING:
    from spectramr.config.schemas.data import DataConfigSchema

#: How a Noise2Noise strategy forms its training target from the published
#: repetition stack (``data.n2n_pairing``), and the training ``target_mode`` each
#: one requires. ``ordered`` keeps a split mode's two halves in order, since at a
#: split angle other than 45 degrees they carry different noise variances.
N2N_PAIRINGS: dict[str, frozenset[str]] = {
    "random_pair": frozenset({"rep_pair"}),
    "one_vs_rest_mean": frozenset({"phase_aligned_mean"}),
    "ordered": frozenset({"r2r", "nullspace_r2r"}),
    # Slot 1 is read by the model as its kernel source, slot 2 is the target.
    "kernel_source": frozenset({"rep_pair"}),
    # Slots 1 and 2 are handed to the model, which trains error directions on them.
    "direction_pair": frozenset({"rep_pair"}),
}

#: Modes whose target is an average of repetitions; the only ones under which
#: ``emit_alternate_input`` publishes a second repetition.
AVERAGING_TARGET_MODES: frozenset[str] = frozenset({"complex_mean", "phase_aligned_mean"})


def emit_alternate_input_needs_a_second_repetition(data: "DataConfigSchema") -> None:
    """``emit_alternate_input`` is read by an m4raw split with an averaging target.

    It publishes repetition 1, so it needs repetitions loaded; and only an
    averaging target (on either split) ever emits it, so any other
    combination would leave the knob unread (non-negotiable 8).
    """
    if not data.emit_alternate_input:
        return
    served = {data.target_mode, data.val_target_mode or data.target_mode}
    if data.dataset_type != "m4raw":
        reason = f"dataset_type={data.dataset_type!r} never builds it"
    elif data.use_repetitions is False:
        reason = "use_repetitions: false loads only the first repetition"
    elif not served & AVERAGING_TARGET_MODES:
        reason = (
            f"neither split averages repetitions (target_mode={data.target_mode!r}, "
            f"val_target_mode={data.val_target_mode!r}), and only an averaging "
            "split publishes input_alt"
        )
    else:
        return
    raise ValueError(f"data.emit_alternate_input: true is unread here: {reason}.")


def emit_heldout_repetitions_needs_repetitions(data: "DataConfigSchema") -> None:
    """``emit_heldout_repetitions`` is read by the m4raw validation split only.

    A split-mode validation split never reaches here (``val_target_mode`` is required
    under one); the dataset refuses the remaining cases it alone can see.
    """
    if not data.emit_heldout_repetitions:
        return
    if data.dataset_type != "m4raw":
        reason = f"dataset_type={data.dataset_type!r} never builds it"
    elif data.use_repetitions is False:
        reason = "use_repetitions: false loads only the first repetition"
    elif served_coil_mode(data.coils) not in ("none", "flatten"):
        # A coil combine or compression rewrites the main k-space keys and not
        # heldout_*, so the judge would compare a combined output with raw coils.
        reason = (
            f"coils.processing_mode={served_coil_mode(data.coils)!r} combines or compresses "
            "the coils of the scored k-space but not of the held-out repetitions, and "
            "an RSS combine breaks E<y_a, y_b> = P(x); use 'none' or 'flatten'"
        )
    else:
        return
    raise ValueError(f"data.emit_heldout_repetitions: true is unread here: {reason}.")


def triplet_route_serves_phase_aligned_mean(data: "DataConfigSchema") -> None:
    """``m4raw_triplet`` serves the registered NEX averages, which are phase-aligned
    means by construction (``nex_averaging.AVERAGE_MODE``), so any other declared
    ``target_mode`` would name a target the route never builds."""
    if data.dataset_type == "m4raw_triplet" and data.target_mode != "phase_aligned_mean":
        raise ValueError(
            "data.dataset_type 'm4raw_triplet' serves phase_aligned_mean NEX averages; "
            f"data.target_mode={data.target_mode!r} is not built there. Declare "
            "target_mode: phase_aligned_mean."
        )
    return


def m4raw_route_refuses_svd(data: "DataConfigSchema") -> None:
    """The M4Raw repetition dataset applies no SVD compression and raises on ``svd`` at
    construction; refusing it here moves that failure from train time to load time."""
    if data.dataset_type == "m4raw" and served_coil_mode(data.coils) == "svd":
        raise ValueError(
            "data.dataset_type 'm4raw' applies no SVD coil compression; "
            "coils.processing_mode 'svd' (also derived from "
            "physics.coil_processing.compression.method: svd) is wired only on "
            "dataset_type 'kspace'. Use 'none' or 'rss_image' here, or dataset_type 'kspace'."
        )
    return


def n2n_pairing_matches_its_target(data: "DataConfigSchema") -> None:
    """``n2n_pairing`` is read by the m4raw single-contrast route, and each
    pairing names the training ``target_mode`` that builds what it draws from. A split target is
    split by the Noise2Noise strategy, which reads its halves only under ``ordered``."""
    split = N2N_PAIRINGS["ordered"]
    if data.target_mode in split and data.n2n_pairing != "ordered":
        raise ValueError(
            f"data.target_mode={data.target_mode!r} is split by NoiseToNoiseStrategy, which "
            f"reads the halves under n2n_pairing 'ordered'; got {data.n2n_pairing!r}. Without "
            "it nothing splits the measured repetition and the arm trains the identity."
        )
    if data.n2n_pairing is None:
        return
    required = N2N_PAIRINGS[data.n2n_pairing]
    if data.dataset_type != "m4raw":
        reason = f"dataset_type={data.dataset_type!r} never publishes a repetition stack"
    elif data.use_repetitions is False:
        reason = "use_repetitions: false loads only the first repetition"
    elif not data.pairing.single_contrast:
        reason = "only the single-contrast route publishes the stack"
    elif data.target_mode not in required:
        reason = (
            f"target_mode={data.target_mode!r}, but {data.n2n_pairing!r} draws from "
            f"what target_mode in {sorted(required)} builds"
        )
    elif data.n2n_pairing == "one_vs_rest_mean" and not data.nex_target_exclude_input:
        reason = "the mean of the OTHER repetitions needs nex_target_exclude_input: true"
    else:
        return
    raise ValueError(f"data.n2n_pairing={data.n2n_pairing!r} is invalid here: {reason}.")
