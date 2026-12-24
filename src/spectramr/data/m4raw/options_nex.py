"""The M4Raw repetition dataset's option checks, second half: alternate and held-out repetitions,
the NEX target and fallback, registration and its shift store, and the input-repetition draw."""

from __future__ import annotations

from spectramr.core.env import cache_root
from spectramr.data.acquired_support import ACQUIRED_SUPPORT_KEY
from spectramr.data.m4raw.constants import _VALID_NEX_FALLBACKS
from spectramr.data.m4raw.nex_shift_store import NexShiftStore
from spectramr.data.m4raw.pair_draw import OrderedPairDraw
from spectramr.data.m4raw_registration import VALID_NEX_REGISTRATIONS
from spectramr.data.plane_spec.m4raw_input_repetition import (
    InputRepetitionDraw,
    validate_input_repetition,
)
from spectramr.data.plane_spec.m4raw_modes import (
    _SINGLE_REP_SPLIT_MODES,
    SAME_REPETITION_MODE,
)


class M4RawNexOptions:
    """Validates and binds the repetition, NEX and registration options."""

    def _configure_nex(
        self,
        *,
        use_repetitions,
        coil_processing_mode,
        single_contrast,
        target_mode,
        nex_target_exclude_input,
        nex_fallback,
        nex_registration,
        nex_shift_root,
        nex_shifts_missing,
        slice_level_records,
        emit_alternate_input,
        emit_heldout_repetitions,
        n2n_pairing,
        input_repetition,
        phase_encode_axis,
        pair_seed,
        emit_target_alt,
        substitute_unreadable_groups,
    ) -> None:
        """Validate and bind the repetition, NEX and registration options, in the owner's order."""
        self.emit_alternate_input = bool(emit_alternate_input)
        self.emit_heldout_repetitions = bool(emit_heldout_repetitions)
        if self.emit_alternate_input and not use_repetitions:
            raise ValueError(
                "[M4Raw] emit_alternate_input publishes a SECOND repetition, and "
                "use_repetitions=False loads only the first."
            )
        if self.emit_alternate_input and target_mode in _SINGLE_REP_SPLIT_MODES:
            raise ValueError(
                f"[M4Raw] target_mode={target_mode!r} refuses emit_alternate_input: the split "
                "serves one repetition, so it has no other repetition to publish."
            )
        # Leave-one-out NEX target: exclude the input rep (rep 0) from the
        # averaged target so target and input noise are uncorrelated. Default
        # False keeps the all-reps average (byte-identical legacy behaviour).
        # Trades one rep of √N SNR for an unbiased target; only engages when
        # >=3 reps exist (with 2 reps the LOO target would be a single noisy
        # rep, defeating the purpose — it falls back to the all-reps average).
        self.nex_target_exclude_input = nex_target_exclude_input
        # Rep counts already reported by `_note_loo_declined`. The gate above is
        # contrast-dependent (#695): M4Raw ships FLAIR at 2 reps and T1/T2 at 3,
        # so a `single_contrast` run holds all three and LOO fires for some
        # samples and not others. That makes the reported PSNR/SSIM an average
        # over two different references, and it used to be invisible in every
        # log. Per-sample logging would be a hot-path GPU-free but IO-heavy
        # spam, so report each distinct rep count once per worker.
        self._loo_declined_reported: set[int] = set()
        if nex_fallback not in _VALID_NEX_FALLBACKS:
            raise ValueError(
                f"[M4Raw] Unknown nex_fallback: {nex_fallback!r}. "
                f"Valid: {sorted(_VALID_NEX_FALLBACKS)}"
            )
        self.nex_fallback = nex_fallback
        if nex_registration not in VALID_NEX_REGISTRATIONS:
            raise ValueError(
                f"[M4Raw] Unknown nex_registration: {nex_registration!r}. "
                f"Valid: {sorted(VALID_NEX_REGISTRATIONS)}"
            )
        if nex_registration != "none" and target_mode in _SINGLE_REP_SPLIT_MODES:
            raise ValueError(
                f"[M4Raw] nex_registration={nex_registration!r} registers repetitions "
                f"against each other, and target_mode={target_mode!r} builds both halves "
                "from one repetition; there is nothing to register."
            )
        if (
            phase_encode_axis is not None
            and coil_processing_mode == "rss"
            and target_mode in _SINGLE_REP_SPLIT_MODES
        ):
            raise ValueError(
                f"[M4Raw] target_mode={target_mode!r} serves a split derivative of the "
                f"repetition, so the {ACQUIRED_SUPPORT_KEY!r} field (the lines the scanner "
                "acquired, published under coils.processing_mode: rss with data.acquisition "
                "declared) would not describe the served input. Drop data.acquisition or use "
                "a repetition target_mode."
            )
        self.nex_registration = nex_registration
        if nex_shift_root is not None and nex_registration == "none":
            raise ValueError(
                "[M4Raw] nex_shift_root holds registration shifts and nex_registration is "
                "'none'; nothing would read them. Declare nex_registration: translation."
            )
        self._shift_store = (
            None
            if nex_shift_root is None
            else NexShiftStore.declared(nex_shift_root, nex_shifts_missing)
        )
        # One group's shifts, keyed by the repetition files that loaded; a group
        # is estimated once per worker however many of its slices are drawn.
        self._shift_cache: dict[tuple[str, ...], list[tuple[float, float]]] = {}
        # Where each memoised group's shifts came from: store, cache or computed.
        self._shift_sources: dict[tuple[str, ...], str] = {}
        self._shift_cache_root = cache_root()
        self.input_repetition = validate_input_repetition(
            input_repetition,
            target_mode=target_mode,
            use_repetitions=use_repetitions,
            single_contrast=single_contrast,
            nex_target_exclude_input=nex_target_exclude_input,
            has_coil_maps=self._coil_maps is not None,
            n2n_pairing=n2n_pairing,
        )
        self._draw_input = InputRepetitionDraw(self.input_repetition)
        # rep_pair + random draws the input and target together, same_repetition + random
        # the one repetition that is both; the stream above serves phase_aligned_mean only.
        self._draw_pair: OrderedPairDraw | None = None
        if self.input_repetition == "random" and target_mode in ("rep_pair", SAME_REPETITION_MODE):
            if pair_seed is None:
                raise ValueError(
                    f"[M4Raw] input_repetition='random' under target_mode={target_mode!r} needs "
                    "pair_seed (run.seed) to key the repetition draw."
                )
            self._draw_pair = OrderedPairDraw(pair_seed)
        if emit_target_alt and (
            target_mode != "rep_pair"
            or self.input_repetition != "first"
            or n2n_pairing is not None
            or not single_contrast
            or not use_repetitions
        ):
            raise ValueError(
                "[M4Raw] emit_target_alt (val_target_mode: all_other_reps) needs "
                "target_mode='rep_pair', input_repetition='first', no n2n_pairing, "
                f"single_contrast and repetitions loaded; got target_mode={target_mode!r}, "
                f"input_repetition={self.input_repetition!r}, n2n_pairing={n2n_pairing!r}, "
                f"single_contrast={single_contrast}, use_repetitions={use_repetitions}."
            )
        self.emit_target_alt = bool(emit_target_alt)
        self.substitute_unreadable_groups = bool(substitute_unreadable_groups)
        self.slice_level_records = bool(slice_level_records)
