"""Target-mode fields of DataConfigSchema."""

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

TargetMode = Literal[
    "complex_mean", "phase_aligned_mean", "rep_pair", "r2r", "nullspace_r2r", "same_repetition"
]

#: The values ``data.target_mode`` accepts; the M4Raw dataset validates against this same set.
VALID_TARGET_MODES: frozenset[str] = frozenset(get_args(TargetMode))


class _DataTargetFields(BaseModel):
    model_config = ConfigDict(protected_namespaces=(), extra="ignore", frozen=True)

    target_mode: TargetMode = Field(
        default="complex_mean",
        description=(
            "M4Raw NEX target. 'r2r' is Recorrupted-to-Recorrupted (Pang 2021): "
            "BOTH halves are built from the input repetition alone as "
            "input = y + alpha*z, target = y - z/alpha with z ~ CN(0, Sigma_n) "
            "drawn fresh per sample, so Cov(input, target) = Sigma_n - Sigma_z = 0 "
            "and the L1/L2 minimiser is the clean image. 'nullspace_r2r' builds "
            "the same pair with NO drawn noise: it projects the whitened coil "
            "vector onto two orthogonal unit vectors mixing the ESPIRiT "
            "direction with a null-space direction at data.r2r_split_angle_deg, "
            "so the halves share the clean image and have uncorrelated noise "
            "(R2R with tau = tan(angle)), each re-expanded to the rank-one coil "
            "image. These two are the only modes that need ONE excitation, so "
            "they are the only ones deployable on a single-repetition scan. Both "
            "are second-moment constructions: a "
            "per-acquisition artefact appears in both halves with the same sign "
            "and is PRESERVED, not removed -- use 'rep_pair' to decorrelate that. "
            "'complex_mean' plain-averages complex k-space "
            "(legacy; cancels signal under inter-rep phase drift). "
            "'phase_aligned_mean' corrects each rep's global phase to rep0 first. "
            "'rep_pair' is the Noise2Noise target: ONE other repetition, phase-"
            "aligned to the input repetition, never averaged, so the target's "
            "noise is independent of the input's and the SNR is that of a single "
            "repetition; it requires nex_target_exclude_input: true and >= 2 "
            "repetitions per group (a 1-repetition group has no pair and raises "
            "whatever nex_fallback says). "
            "'same_repetition' serves the input repetition itself, fully sampled: "
            "the pure k-space fill-in task, in which the input's measured lines "
            "equal the target's and nothing is denoised. Training only; pair it "
            "with a val_target_mode that never contains the input (e.g. 'rep_pair' "
            "with nex_target_exclude_input: true, or 'all_other_reps') to compare it with other "
            "targets; nex_target_exclude_input is then read by the validation split only, "
            "and the training target stays the input repetition itself."
        ),
    )
    val_target_mode: (
        Literal["complex_mean", "phase_aligned_mean", "rep_pair", "all_other_reps"] | None
    ) = Field(
        default=None,
        description=(
            "M4Raw NEX target for the VALIDATION split only. None (default) "
            "serves data.target_mode on both splits. 'r2r' is excluded here at "
            "the TYPE level, and that exclusion is the reason the knob exists: "
            "r2r draws a fresh z on every __getitem__, so an r2r validation "
            "target is a different random image each epoch. PSNR against it "
            "measures the draw rather than the model, and best-checkpoint "
            "selection (track_best_metric) would keep whichever epoch drew the "
            "kindest noise. Declaring the SAME val_target_mode across a cohort "
            "is also what makes its arms comparable: the validation reference "
            "is then ONE fixed definition while the training target varies per "
            "arm, so a PSNR difference is attributable to the training target. "
            "'all_other_reps' fixes the input at repetition 0 and publishes every "
            "other repetition as a reference: `target` (repetition 1), `target_alt` "
            "(repetition 2, zero-filled with `target_alt_present` False on a "
            "two-repetition group), both in the input's frame and scale; it needs "
            "nex_target_exclude_input: true and no n2n_pairing. "
            "Read by dataset_type 'm4raw' only."
        ),
    )
    r2r_alpha: float = Field(
        default=1.0,
        gt=0.0,
        description=(
            "Recorruption strength for data.target_mode='r2r'. Read ONLY under "
            "that mode. alpha CANCELS from the decorrelation identity "
            "(Cov(y + alpha*z, y - z/alpha) = Sigma_n - Sigma_z for every "
            "alpha > 0), so it does not trade bias -- it trades VARIANCE between "
            "the two halves: the input carries (1 + alpha^2)*Sigma_n and the "
            "target (1 + 1/alpha^2)*Sigma_n. alpha=1.0 (default) splits it evenly "
            "at 2*Sigma_n each; alpha<1 gives a cleaner input and a noisier "
            "target, alpha>1 the reverse."
        ),
    )
    r2r_covariance_source: Literal["committed", "self_calibrated"] = Field(
        default="committed",
        description=(
            "Where data.target_mode='r2r' gets the Sigma_n it draws from. Read "
            "ONLY under that mode. 'committed' (default) uses the matrix in "
            "m4raw_noise.py, which scopes itself to 7 subjects from one M4Raw "
            "study series and warns that receiver gain may differ elsewhere -- "
            "and R2R's decorrelation Cov(y + a*z, y - z/a) = Sigma_n - Sigma_z "
            "is exact only where the two match, so every arm inherits that "
            "scope. 'self_calibrated' fits Sigma_n per scan from that scan's own "
            "coil null space, where a physical image is rank one and the "
            "residual is pure noise, and needs no second repetition. Measured "
            "against a known Sigma on synthetic 4-coil data: ~1% relative "
            "Frobenius error and unbiased from 0.5x to 2x the committed noise "
            "level, degrading to ~22% with a 13% high bias at 4x, where ESPIRiT's "
            "own maps blur and the null space starts to contain signal. Under "
            "'self_calibrated' the validation split also fits and publishes each "
            "scan's Sigma_n as `noise_covariance` (one fit per group per loader "
            "worker), so validation.scoring.recorrupted_inference draws from the "
            "same source training did."
        ),
    )
    r2r_split_angle_deg: float = Field(
        default=45.0,
        gt=0.0,
        lt=90.0,
        description=(
            "Split angle theta for data.target_mode='nullspace_r2r', read ONLY "
            "under that mode. The input half carries 1/cos^2(theta) and the "
            "target half 1/sin^2(theta) times the SENSE-combined noise variance, "
            "i.e. R2R with tau = tan(theta); 45.0 (default) is the symmetric "
            "tau = 1 split. The open interval is enforced because at either end "
            "one half divides by zero."
        ),
    )
    r2r_whitening: Literal["none", "committed", "self_calibrated"] = Field(
        default="committed",
        description=(
            "Whitener for data.target_mode='nullspace_r2r', read ONLY under that "
            "mode. The halves are uncorrelated when the whitener matches the "
            "scan's Sigma_n up to a SCALAR: the residual correlation is "
            "u1^H (S^-1/2 Sigma S^-1/2 - I) u2, zero for a pure receiver-gain "
            "error. 'committed' (the default) uses the matrix in m4raw_noise.py, "
            "whose shape is what matters, and the mode runs only on the array "
            "that matrix describes; 'none' (W = I) is exact only for white noise, "
            "so on M4Raw it is the planted violation, never a default; "
            "'self_calibrated' fits Sigma_n per scan from its coil null space."
        ),
    )
