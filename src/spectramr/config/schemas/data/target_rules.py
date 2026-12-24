"""Target-mode rules of DataConfigSchema, as pure functions over the model."""

from typing import TYPE_CHECKING, Any

from spectramr.config.schemas.loader import served_coil_mode
from spectramr.config.schemas.target_composition_rules import (
    TargetCompositionFacts,
    target_composition_refusals,
)

if TYPE_CHECKING:
    from spectramr.config.schemas.data import DataConfigSchema


def target_composition_is_legal(data: "DataConfigSchema") -> None:
    """The input/target composition is one the M4Raw loader honours.

    The rules are owned by :mod:`target_composition_rules`, which the dataset
    asks too: ``input_repetition: random`` where it would go unread, ``rep_pair``
    without leave-one-out and an ill-formed ``all_other_reps`` all raise.
    """
    refusals = target_composition_refusals(
        TargetCompositionFacts(
            target_mode=data.target_mode,
            val_target_mode=data.val_target_mode,
            input_repetition=data.input_repetition,
            nex_target_exclude_input=data.nex_target_exclude_input,
            n2n_pairing=data.n2n_pairing,
            use_repetitions=data.use_repetitions is not False,
            single_contrast=data.pairing.single_contrast,
            has_coil_maps=data.coil_maps_root is not None,
            dataset_type=data.dataset_type,
            coil_processing_mode=served_coil_mode(data.coils),
        )
    )
    if refusals:
        raise ValueError("; ".join(refusals) + ".")
    return


def nex_fallback_is_read_only_under_leave_one_out(data: Any) -> Any:
    """``nex_fallback`` is consumed only by the leave-one-out branch.

    With the all-reps reference the knob is never read, and an unread knob
    must raise rather than sit in the YAML advertising a choice that was
    never made (CLAUDE.md non-negotiable 8).
    """
    if isinstance(data, dict):
        mode = data.get("target_mode")
        if mode != "r2r" and "r2r_covariance_source" in data:
            raise ValueError(
                "data.r2r_covariance_source is read only under "
                "data.target_mode='r2r' (it selects the Sigma_n that mode "
                f"draws from); declaring it with target_mode={mode!r} states a "
                "calibration choice nothing acts on (non-negotiable 8). Remove "
                "it, or set target_mode: r2r."
            )
        if mode != "r2r" and "r2r_alpha" in data:
            raise ValueError(
                "data.r2r_alpha is read only under data.target_mode='r2r' (it "
                "scales the recorruption that mode draws); declaring it with "
                f"target_mode={mode!r} advertises a choice that is never made "
                "(CLAUDE.md non-negotiable 8). Drop it, or select 'r2r'."
            )
        for knob in ("r2r_split_angle_deg", "r2r_whitening"):
            if mode != "nullspace_r2r" and knob in data:
                raise ValueError(
                    f"data.{knob} is read only under data.target_mode="
                    f"'nullspace_r2r' (it shapes that mode's coil split); "
                    f"declaring it with target_mode={mode!r} advertises a "
                    "choice that is never made (non-negotiable 8). Drop it, "
                    "or select 'nullspace_r2r'."
                )
        if mode in ("r2r", "nullspace_r2r") and data.get("val_target_mode") is None:
            raise ValueError(
                f"data.target_mode={mode!r} builds a FRESH random split on every "
                "__getitem__, so a validation target in that mode is a different "
                "random image each epoch: PSNR against it measures the draw, "
                "not the model, and best-checkpoint selection would keep the "
                "luckiest epoch rather than the best one. Declare "
                "data.val_target_mode (e.g. 'phase_aligned_mean') to give the "
                "validation split a fixed reference; the split stays on the "
                "training split, which is the only split that needs it."
            )
        fallback = data.get("nex_fallback", "error")
        if fallback != "error" and not data.get("nex_target_exclude_input", False):
            raise ValueError(
                "data.nex_fallback is read only when data.nex_target_exclude_input "
                "is true (it decides what a <3-repetition group does under "
                f"leave-one-out); nex_fallback={fallback!r} with the all-reps "
                "reference is an unread knob. Drop it, or enable leave-one-out."
            )
    return data


def r2r_requires_a_linear_path_to_the_loss(data: "DataConfigSchema") -> None:
    """R2R decorrelation survives linear maps only.

    ``Cov(A a, A b) = A Cov(a, b) A^H``, so the identity
    ``Cov(input, target) = 0`` that makes the L1/L2 minimiser the CLEAN image
    is preserved by every linear stage between injection and loss -- the
    percentile divide (one scalar per subject, applied to both halves),
    ``ifft2c`` (unitary), channel interleaving. It is destroyed by a
    nonlinearity, and destroyed SILENTLY: training converges, the loss falls,
    and the network has learned the wrong fixed point.

    Two stages in this pipeline are nonlinear, so under ``r2r`` both raise
    rather than degrade (CLAUDE.md non-negotiable 3):

    * ``coils.processing_mode`` other than ``none``. ``rss`` computes
      ``|I|_rss * exp(j*angle(I_ref))`` -- phase-preserving, but the MODULUS
      is nonlinear. It maps Gaussian to Rician, so ``E[|target|] != |x|``.
      ``magnitude``/``rss_image`` are worse, ``svd`` fits its basis to the
      data so it is not a fixed linear map either.
    * ``processing.enable_log_scaling``. ``log1p`` on magnitude is nonlinear.

    ``nullspace_r2r`` is held to the same two, and for a second reason on
    the first: it splits the PHYSICAL coil vector, which a combine removes.
    """
    if data.target_mode not in ("r2r", "nullspace_r2r"):
        return
    if served_coil_mode(data.coils) != "none":
        raise ValueError(
            f"data.target_mode={data.target_mode!r} requires "
            "data.coils.processing_mode='none', "
            f"got {served_coil_mode(data.coils)!r}. R2R decorrelates the two "
            "halves in the second moment, which survives LINEAR maps only; a "
            "coil combine that takes a magnitude turns the Gaussian residual "
            "Rician, so E[target] is no longer the clean image and the trained "
            "fixed point is wrong. Nothing downstream can detect this -- the "
            "loss still falls. Serve the coils uncombined (4 coils -> 8 "
            "interleaved real channels for M4Raw)."
        )
    if data.processing.enable_log_scaling:
        raise ValueError(
            f"data.target_mode={data.target_mode!r} is incompatible with "
            "data.processing.enable_log_scaling=True: log1p on magnitude is "
            "nonlinear, so it breaks the R2R decorrelation the same way a "
            "magnitude coil combine does. The percentile divide alone is safe "
            "(one scalar per subject, applied to both halves, and a common "
            "scalar divides out of the covariance)."
        )
    return


def slice_level_records_is_read_by_m4raw_only(data: "DataConfigSchema") -> None:
    """``slice_level_records`` is consumed only by the m4raw route.

    On any other ``dataset_type`` the knob would sit in the YAML advertising
    a per-slice index that is never built (CLAUDE.md non-negotiable 8).
    ``mode="after"`` so an alias spelling has already been canonicalised by
    ``validate_dataset_type`` before the comparison.
    """
    if data.slice_level_records and data.dataset_type != "m4raw":
        raise ValueError(
            "data.slice_level_records is read only by dataset_type 'm4raw' (the "
            f"M4Raw repetition loader); dataset_type={data.dataset_type!r} never "
            "builds a per-slice index, so the knob would be unread. Drop it, or "
            "set dataset_type: m4raw."
        )
    return


def nex_shift_knobs_are_read(data: "DataConfigSchema") -> None:
    """The shift store is read only by a registering run, and its policy only with a store."""
    if data.nex_shift_root is not None and data.nex_registration == "none":
        raise ValueError(
            "data.nex_shift_root holds registration shifts and data.nex_registration is "
            "'none'; nothing would read them. Declare nex_registration: translation."
        )
    if "nex_shifts_missing" in data.model_fields_set and data.nex_shift_root is None:
        raise ValueError(
            "data.nex_shifts_missing is read only with data.nex_shift_root; without a "
            "store there is no entry to be missing."
        )
    return
