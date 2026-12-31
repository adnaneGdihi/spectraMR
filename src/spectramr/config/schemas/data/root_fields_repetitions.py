"""Repetition and coil-map fields of DataConfigSchema."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class _DataRepetitionFields(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), extra="forbid", frozen=True)

    emit_alternate_input: bool = Field(
        default=False,
        description=(
            "M4Raw only. Under an averaging target ('complex_mean' / "
            "'phase_aligned_mean', typically the validation split's "
            "val_target_mode), also publish `input_alt`: repetition 1, "
            "phase-aligned to the input repetition, in the input's interleaved "
            "layout, so a consumer can grade the model's output across two real "
            "repetitions. A split-mode (r2r) training split emits nothing. Needs "
            "use_repetitions and >= 2 repetitions per group; the loader refuses "
            "a group with fewer."
        ),
    )
    emit_heldout_repetitions: bool = Field(
        default=False,
        description=(
            "M4Raw only, VALIDATION split only. Also publish `heldout_a`, `heldout_b` and the "
            "per-sample flag `heldout_b_present` (False, with a zero-filled heldout_b, on a "
            "2-repetition group such as FLAIR, whose only held-out repetition is the rep_pair "
            "target, so every judge skips it): the repetitions other than the input, "
            "registered and phase-aligned to it, so the held-out ring judge "
            "(ring_heldout_slope_*, ring_unsupported_power_*, ring_power_over_signal_*) can "
            "score the output against acquisitions the model never read. heldout_a is the "
            "last other repetition, heldout_b the first (under val_target_mode rep_pair, the "
            "target). rep_cross_error, rep_heldout_error and n2n_pairing 'direction_pair' "
            "score against heldout_a and require this knob. Refused on a split mode, the "
            "cross-contrast route, "
            "an RSS coil combine and a 1-repetition group."
        ),
    )
    n2n_pairing: (
        Literal["random_pair", "one_vs_rest_mean", "ordered", "kernel_source", "direction_pair"]
        | None
    ) = Field(
        default=None,
        description=(
            "M4Raw single-contrast route, training split only. When set, the loader "
            "serves no target: it publishes `kspace_reps`, a stack whose slot 0 is the "
            "input and whose other slots are every other repetition in the input's "
            "frame ('random_pair' needs target_mode 'rep_pair'; 'one_vs_rest_mean' "
            "needs 'phase_aligned_mean') or a split mode's target half ('ordered' "
            "needs 'r2r' or 'nullspace_r2r'; 'kernel_source' needs 'rep_pair' and groups "
            "of three: slot 1 is handed to the model as `kernel_source`, slot 2 is the "
            "target; 'direction_pair' needs the same and hands slots 1 and 2 to the "
            "model as `repetition_pair`). NoiseToNoiseStrategy forms the training "
            "target from that stack: a random other repetition per sample, the mean of "
            "the others, or the target half as given. Validation keeps val_target_mode."
        ),
    )
    coil_maps_root: str | None = Field(
        default=None,
        description=(
            "M4Raw single-contrast route only. Directory of per-scan ESPIRiT coil "
            "maps written by scripts/precompute_m4raw_coil_maps.py, one "
            "<patient>_<contrast>.pt per repetition group, estimated from the "
            "phase-aligned mean of every repetition. When set, every subject on "
            "both splits carries `sensitivity_complex`/`sensitivity` from that "
            "file, `nullspace_r2r` splits with it instead of running ESPIRiT per "
            "load, and a declared `espirit_sensitivity` transform only checks it. "
            "A file whose slice count, coil count, matrix size or calibration "
            "(acs 24, kernel 6, threshold 0.95) differs raises. Needs "
            "coils.processing_mode: none."
        ),
    )
    coil_maps_missing: Literal["raise", "estimate"] = Field(
        default="raise",
        description=(
            "Read only with data.coil_maps_root: what a group whose map file does "
            "not exist does. 'raise' (default) stops the run, so an unpopulated "
            "cache cannot hide behind a silent recompute; 'estimate' runs the same "
            "recipe in the loader (0.8-2.3 s per slice, per load) and logs the "
            "first miss once per worker. A file that exists but mismatches raises "
            "under either."
        ),
    )
    coil_maps_recipe: Literal["all_reps_mean", "input_repetition"] = Field(
        default="all_reps_mean",
        description=(
            "Read only with data.coil_maps_root: which repetitions the stored maps "
            "were estimated from. 'all_reps_mean' (default; every file written "
            "before the recipe was recorded) is the phase-aligned mean of every "
            "repetition. 'input_repetition' is the repetition served as `input` "
            "alone, for an arm graded against the leave-one-out mean of the others, "
            "whose maps must not be estimated from that reference. A file written "
            "with the other recipe raises; scripts/precompute_m4raw_coil_maps.py "
            "--recipe writes either."
        ),
    )
    coil_maps_acs_size: int | None = Field(
        default=None,
        gt=0,
        description=(
            "Read only with data.coil_maps_root: the ESPIRiT ACS width the stored "
            "maps were estimated with (precompute --acs-size). Unset keeps the "
            "per-scan default (24). Set it to the masked input's ACS band "
            "(round(W * center_fraction)) so the stored maps equal what ESPIRiT on "
            "the masked input would return. A file with another width raises."
        ),
    )
    noise_fit_support_policy: Literal["band", "acs"] = Field(
        default="band",
        description=(
            "Which phase-encode columns the per-scan Sigma_n fit uses (the "
            "self-calibrated r2r draw, and the self-calibrated nullspace_r2r "
            "whitener; read only there). 'band' (default) requires one contiguous "
            "band and raises on anything else, because scattered undersampling "
            "aliases signal into the coil null space (2-5x the true trace, "
            "measured). 'acs' fits a non-band support on its contiguous run "
            "through the k-space centre, corrects by that run's fraction, and "
            "logs the leak bound mean|d s_hat|/f_ACS from the maps (PAPER.md "
            "Proposition 14). A band is fitted whole under either."
        ),
    )
    noise_covariance_root: str | None = Field(
        default=None,
        description=(
            "M4Raw, where a per-scan Sigma_n is fitted (see noise_fit_support_policy): "
            "directory holding noise_covariance.json from "
            "scripts/precompute_m4raw_noise_covariance.py. The loader reads each group's "
            "Sigma_n from it instead of fitting it in every DataLoader worker (#3117). A "
            "store fitted with another support policy, slice window or calibration raises."
        ),
    )
    noise_covariance_missing: Literal["raise", "fit"] = Field(
        default="raise",
        description=(
            "Read only with data.noise_covariance_root: what a group absent from the "
            "store does. 'raise' (default) stops the run; 'fit' runs the loader's own fit."
        ),
    )
    nex_target_exclude_input: bool = Field(
        default=False,
        description=(
            "M4Raw leave-one-out NEX target: drop the input rep (rep 0) from the "
            "averaged target so target and input noise are uncorrelated (removes "
            "the bias toward preserving 1/N of the input noise). Trades one rep of "
            "sqrt(N) SNR for an unbiased target; only engages with >=3 reps. "
            "Default False keeps the all-reps average. NOTE: enabling this changes "
            "the reference the PSNR/SSIM metrics grade against, so runs are not "
            "numerically comparable to all-reps-target runs — flip cohort-wide."
        ),
    )
    nex_fallback: Literal["error", "all_reps"] = Field(
        default="error",
        description=(
            "Read only under nex_target_exclude_input=true: what a group with "
            "fewer than 3 repetitions does (M4Raw FLAIR ships 2, T1/T2 ship 3). "
            "'error' (default) refuses at dataset construction, so a leave-one-out "
            "run can never silently grade some contrasts against the correlated "
            "all-reps reference (#695). 'all_reps' accepts that reference for the "
            "short groups as a DECLARED, logged choice; the run's metrics then "
            "average over two reference definitions and the paper must say so."
        ),
    )
    nex_registration: Literal["none", "translation"] = Field(
        default="none",
        description=(
            "M4Raw: register the repetitions of a group onto the input repetition "
            "before the NEX target is averaged from them (#2849). 'translation' "
            "estimates one in-plane shift per repetition from the group's central "
            "slices and undoes it as a k-space phase ramp, so subject motion "
            "between repetitions does not superpose shifted images in the target "
            "(on the kspace_filling manifests 25 of 60 groups moved more than "
            "0.5 px). 'none' (default) averages them as acquired. Through-plane "
            "motion and rotation are not corrected."
        ),
    )
    nex_shift_root: str | None = Field(
        default=None,
        description=(
            "M4Raw, with nex_registration 'translation': directory holding nex_shifts.json "
            "from scripts/precompute_m4raw_nex_shifts.py. The loader reads each group's "
            "shifts from it instead of estimating them in every DataLoader worker, every "
            "epoch (#2977). A store made with another window or upsampling raises."
        ),
    )
    nex_shifts_missing: Literal["raise", "estimate"] = Field(
        default="raise",
        description=(
            "Read only with data.nex_shift_root: what a group absent from the store does. "
            "'raise' (default) stops the run; 'estimate' runs the loader's own estimate."
        ),
    )
    input_repetition: Literal["first", "random"] = Field(
        default="first",
        description=(
            "M4Raw, training split only: which acquired repetition is the model "
            "input. 'first' (default) serves repetition 0 as the loader always "
            "has. 'random' under target_mode 'phase_aligned_mean' (no leave-one-out) "
            "draws one loaded repetition per sample from a private generator seeded "
            "from torch.initial_seed(), and the mean over ALL repetitions is aligned "
            "to its phase frame. 'random' under target_mode 'rep_pair' (with "
            "nex_target_exclude_input: true, no n2n_pairing) draws one ordered pair "
            "(input k, target j != k) uniformly over the n(n-1) pairs of the group, "
            "keyed on (run.seed, subject pass, group index) so it does not depend on "
            "the workers and replays on resume. 'random' under target_mode "
            "'same_repetition' draws one repetition uniformly with the same key, and "
            "the target is that repetition, fully sampled. The validation split always serves "
            "repetition 0, so scores stay comparable. Requires dataset_type 'm4raw', "
            "pairing.single_contrast true, repetitions loaded and no coil maps; "
            "anything else raises."
        ),
    )
