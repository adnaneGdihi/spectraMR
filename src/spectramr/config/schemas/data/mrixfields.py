"""MRIxFields data block."""

from typing import Literal

from pydantic import BaseModel, Field

from spectramr.config.schemas.data.loader import _DATA_SUBBLOCK


class MRIxFieldsDataConfigSchema(BaseModel):
    """Options specific to the MRIxFields cohort's paired ULF/HF source.

    Six fields sharing one prefix are a sub-block spelled the long way -- the
    same argument that collapsed ``compile_*`` in phase 8.
    """

    model_config = _DATA_SUBBLOCK

    max_resident_volumes: int = Field(
        default=6,
        ge=2,
        le=64,
        description=(
            "How many decoded MRIxFields volumes a DataLoader worker may hold at once "
            "under slice_mode='all_slices' — the RAM bound, ~226 MB per volume (so the "
            "default 6 is ~1.4 GB per worker, times num_workers). It is a budget, not a "
            "hit-rate knob: VolumeBlockedSliceSampler is what turns the budget into reuse "
            "by consuming co-resident containers together. The FLOOR is the widest "
            "container's volume count — multi_source touches N sources plus the target, "
            "so the corpus' four source fields need 5 resident; a budget below that makes "
            "every sample evict the volume the next one needs (the sampler raises rather "
            "than thrash). Raise it to buy larger shuffle blocks, lower it on a RAM-bound "
            "node."
        ),
    )

    output_contrast: str | None = Field(
        default=None,
        description=(
            "For mrixfields_pairing_policy='multi_contrast': which contrast the target "
            "image is (default: the first source contrast in canonical order, T1w)."
        ),
    )

    pairing_policy: Literal[
        "fixed_target",
        "all_pairs",
        "ulf_source",
        "multi_source",
        "multi_contrast",
        "multi_field",
        "prior",
    ] = Field(
        default="all_pairs",
        description=(
            "NOT READ: dataset_type mrixfields is refused by name (data/plane_spec/errors.py). "
            "How MRIxFieldsPairedDataset forms (source,target) field pairs within a "
            "pairing_group (MICCAI MRIxFields2026): 'all_pairs' (any ordered pair; "
            "any-to-any T3), 'fixed_target' (target pinned to mrixfields_target_field; "
            "→ e.g. 7T synthesis T1), 'ulf_source' (source pinned to 0.1T; ULF "
            "enhancement T2), 'multi_source' (B-1.1 travelling-volunteer TUPLE: all "
            "source fields < target stacked as 'sources' against the shared target; "
            "needs mrixfields_target_field), 'multi_contrast' (idea 2.1 relaxometry: all "
            "contrasts at a source field stacked as the encoder input [C,H,W] against "
            "the target-contrast image at mrixfields_target_field; needs "
            "mrixfields_target_field), 'prior' (adaptive: ULF→HF pairs for a group that "
            "has them, identity pairs for unpaired singletons — trains a field-"
            "conditioned prior on a large unpaired pool while validating real recon on "
            "a small paired set), 'multi_field' (the SAME anatomy at every field in "
            "mrixfields_fields stacked as the encoder input [M,H,W], with "
            "mrixfields_heldout_fields emitted separately and never fitted; needs "
            "mrixfields_fields, and emits NO target — the dispersion autoencoder "
            "reconstructs its own input)."
        ),
    )

    fields: list[float] | None = Field(
        default=None,
        description=(
            "For mrixfields_pairing_policy='multi_field': the field strengths (Tesla) "
            "stacked as the encoder input, emitted as channels in THIS declared order "
            "so channel m is fields[m]. Read by no other policy. The order is the "
            "contract the model's `fields` buffer is checked against, so re-ordering "
            "this list re-orders the input channels."
        ),
    )

    heldout_fields: list[float] | None = Field(
        default=None,
        description=(
            "For mrixfields_pairing_policy='multi_field': field strengths (Tesla) "
            "emitted under 'heldout' and NEVER placed in the fitted stack — the "
            "held-out-field extrapolation test (fit 1.5/3/5/7 T, predict 0.1 T). Must "
            "not intersect mrixfields_fields; an overlap would fit the field the test "
            "claims to predict and the test would still produce a number. A group "
            "lacking one of these fields is skipped, exactly as for a missing stack "
            "field."
        ),
    )

    rescale_per_image: bool = Field(
        default=False,
        description=(
            "Re-normalise every SERVED MRIxFields image (slice or volume) to [0,1] by "
            "its own min-max. Default False, because this corpus is ALREADY [0,1] on "
            "disk, so the renorm does not establish a scale — it replaces a meaningful "
            "GLOBAL scale with an arbitrary per-image one.\n\n"
            "That matters because the task is field translation: the model must learn "
            "how intensity maps from one B0 to another. Rescaling the source AND the "
            "target each to exactly [0,1] erases that relationship — the source arrives "
            "pre-scaled to the target's range, so the objective degenerates toward "
            "structure matching and the field conditioning has nothing left to explain.\n\n"
            "The cost grew with slice_mode='all_slices': one slice per volume gave a "
            "roughly comparable gain across samples, but stretching each of ~364 depth "
            "slices independently amplifies a low-dynamic-range slice near the top of "
            "the head to the same [0,1] as mid-brain — a per-slice gain the network "
            "cannot invert, because nothing in the batch records what it was. Enable "
            "only for a corpus that is NOT pre-normalised; flip it cohort-wide, never "
            "per-arm, since it changes the reference the metrics grade against."
        ),
    )

    slice_mode: Literal["central", "all_slices", "volume"] = Field(
        default="all_slices",
        description=(
            "Which slice(s) MRIxFieldsPairedDataset serves per volume. 'all_slices' "
            "(default) expands each pair/tuple to EVERY foreground depth slice — the "
            "volumes are 3-D and every foreground slice is training signal, so serving "
            "one slice would discard ~363/364 of the corpus. A whole-volume-scale "
            "air-slice filter drops the empty MNI end slices, so the per-slice renorm "
            "cannot amplify air to full contrast. 'central' serves only the middle slice "
            "(a debug/smoke shortcut, NOT a training mode). 'volume' emits the whole "
            "[C,H,W,D] for spatial_dims:3 arms (NOT supported with "
            "multi_source/multi_contrast — those raise).\n\n"
            "'all_slices' is affordable because of HOW the epoch is ordered, not because "
            "slices are cheap to fetch. The slices are NOT all held in memory: a worker "
            "keeps at most mrixfields_max_resident_volumes decoded volumes (~226 MB each) "
            "and VolumeBlockedSliceSampler consumes the containers sharing those volumes "
            "together, shuffling within the block. That is tio.Queue's load-few / "
            "emit-many / shuffle-the-buffer algorithm, reimplemented as a torch Sampler "
            "because this dataset emits plain dicts rather than tio.Subject (and because "
            "a Subject would be a PAIR, so a volume shared by N pairs would be decoded N "
            "times). One decode is amortised across every slice of every container that "
            "volume takes part in: a 5-field all_pairs group is 20 containers over 5 "
            "volumes, so 5 decodes serve ~5,000 samples (~240x fewer decodes than a plain "
            "shuffle in simulation).\n\n"
            "Without that ordering the mode is a starvation trap — measured, one full "
            "364x436x364 decode is ~0.51 s and a plain shuffled loader makes nearly every "
            "sample a fresh decode against a ~45-volume / ~10 GB working set. Reading "
            "slices lazily instead does not help: indexed_gzip is NOT installed, so each "
            "dataobj[..., i] on a .nii.gz re-inflates the stream from the start (~14.7 s "
            "for ~250 slices vs ~0.51 s for one full decode). Installing indexed_gzip, or "
            "re-exporting the corpus memmappable, would make the ordering unnecessary "
            "rather than merely faster.\n\n"
            "Note: switching modes changes the population validation metrics average "
            "over, so numbers are not comparable across the flip."
        ),
    )

    target_field: float | None = Field(
        default=None,
        gt=0.0,
        description=(
            "Target field strength (Tesla) when mrixfields_pairing_policy in "
            "{'fixed_target','multi_source','multi_contrast'}."
        ),
    )
