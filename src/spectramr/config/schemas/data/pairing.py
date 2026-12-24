"""Data pairing block."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from spectramr.config.schemas.data.loader import _DATA_SUBBLOCK


class DataPairingConfigSchema(BaseModel):
    """What counts as the INPUT and what counts as the TARGET.

    Every field here answers one question -- given a pile of records on disk,
    which two of them form a training pair?  ``contrasts``/``sessions`` filter
    the input side, ``target_contrasts``/``target_sessions`` the target side
    (each defaulting to its input counterpart), ``bidirectional_mode`` says
    which end of a ULF/HF pair is which, ``hf_resolution`` picks among HF
    variants, ``allow_unpaired`` admits records with no partner at all, and
    ``single_contrast`` switches pairing off entirely.

    The plan called this block ``contrast:``, which is wrong twice over.  Three
    of the eight fields are ULF/HF field-strength pairing with no contrast
    content, and ``data.contrast`` would sit next to the pre-existing
    ``data.input_contrast``/``data.target_contrast`` -- which are
    ``ContrastConfigSchema`` NORMALIZATION specs (percentile, out_range, clamp),
    not selection filters.  Two adjacent blocks whose names differ by a plural
    is a worse collision than the stutter the rename was avoiding.

    Leaf names are carried across unchanged.  ``contrasts`` is NOT renamed to
    ``input_contrasts`` for the same reason: singular-vs-plural is the worst
    available disambiguator against ``data.input_contrast``, and the block
    prefix already does that work.

    ``hf_resolution`` has no manifest v1 column, so the paired route
    (``paired_partition.paired_population``) raises when it is set.
    """

    model_config = _DATA_SUBBLOCK

    contrasts: list[str] | None = Field(
        default=None,
        description="Filter specific contrasts (e.g. ['T1w', 'FLAIR']). If None, load all available.",
    )

    sessions: list[str] | None = Field(
        default=None,
        description="Filter specific sessions (e.g. ['01', '02']). If None, load all.",
    )

    target_contrasts: list[str] | None = Field(
        default=None,
        description="Filter specific target contrasts (e.g. ['T2w']). If None, defaults to `pairing.contrasts`.",
    )

    target_sessions: list[str] | None = Field(
        default=None,
        description="Filter specific target sessions. If None, defaults to `pairing.sessions`.",
    )

    single_contrast: bool = Field(
        default=False,
        description=(
            "Single-contrast mode for M4Raw: load each contrast independently "
            "(no cross-contrast pairing). Each sample = 1 contrast with repetition "
            "averaging. Use for contrast-agnostic training (e.g., universal k-space filling)."
        ),
    )

    cross_contrast_source: Literal["T1", "T2", "FLAIR"] = Field(
        default="T1",
        description=(
            "M4Raw cross-contrast route only: the one contrast every pair takes its "
            "source from. One per arm, because the model is not told which contrast "
            "the reference is. Distinct from `contrasts`, which filters manifest records."
        ),
    )

    cross_contrast_targets: list[Literal["T1", "T2", "FLAIR"]] | None = Field(
        default=None,
        description=(
            "M4Raw cross-contrast route only: the contrasts paired against "
            "cross_contrast_source; None pairs every other contrast."
        ),
    )

    source_layout: Literal["stacked", "separate", "target_only"] = Field(
        default="stacked",
        description=(
            "M4Raw cross-contrast route (single_contrast: false) only: how the "
            "source contrast reaches the model. 'stacked' concatenates it onto "
            "the target along the channel axis. 'separate' serves a target-only "
            "input/target and the source's acquired repetition as "
            "batch['kspace_source'], which a cold-diffusion generator consumes "
            "through model.model_kwargs.reference_channels. 'target_only' serves "
            "the same target without the source: the no-prior control on the "
            "same pairs."
        ),
    )

    stacked_combine: Literal["joint", "per_contrast"] = Field(
        default="joint",
        description=(
            "M4Raw cross-contrast route with source_layout: stacked and "
            "coils.processing_mode: rss_image only: how the coil combine treats the "
            "stacked source and target coils. 'joint' takes one RSS over every coil of "
            "both contrasts (one channel that mixes them). 'per_contrast' takes one RSS "
            "per contrast, so input and target carry one channel per contrast "
            "(source first)."
        ),
    )

    bidirectional_mode: Literal["ulf_to_hf", "hf_to_ulf", "hf_to_hf", "ulf_to_ulf"] = Field(
        default="ulf_to_hf",
        description=(
            "Direction for paired ULF/HF datasets; name is <input>_to_<target>. "
            "'ulf_to_hf' (default): ULF=input, HF=target. "
            "'hf_to_ulf': HF=input, ULF=target (bidirectional testing). "
            "'hf_to_hf' / 'ulf_to_ulf': autoencode a single field — input≡target "
            "by construction; the OPPOSITE arm is DROPPED (target_path set None, "
            "self-supervised branch aliases target=input). Use for stage-1 VAE "
            "pretraining (a translation direction would train a degradation net)."
        ),
    )

    hf_resolution: Literal["highres", "lowres", "unknown"] | None = Field(
        default=None,
        description=(
            "Filter paired manifest records to a specific HF scan resolution. "
            "'highres': only full 3T resolution scans (acq-highres). "
            "'lowres': only downsampled-to-ULF-FOV scans (acq-lowres). "
            "'unknown': preprocessed data where resolution was merged (acq-3t). "
            "None (default): no filtering — use all available HF resolution variants."
        ),
    )

    allow_unpaired: bool = Field(
        default=False,
        description=(
            "Admit target-less ULF records into the val, test and infer splits. "
            "Those samples carry has_target=False, and a supervised train or validation "
            "step raises on them, so set this true only for an arm whose val/test/infer "
            "consumer does not score against a target. Train never admits them here "
            "(see unpaired_training)."
        ),
    )

    unpaired_training: bool = Field(
        default=False,
        description=(
            "Train on independent domain draws: each training sample pairs a domain-A "
            "(primary) volume with a domain-B (target) volume drawn from the same pool "
            "without regard to subject. Required by the cyclegan/cut unpaired batch "
            "contract. Admits target-less records to the train split only; val and "
            "test follow allow_unpaired."
        ),
    )

    disjoint_subjects: bool = Field(
        default=False,
        description=(
            "With unpaired_training: split the training subjects into two alternating "
            "halves, drawing domain A only from one and domain B only from the other, "
            "so no subject supplies both sides."
        ),
    )

    @model_validator(mode="after")
    def _disjoint_requires_unpaired_training(self) -> "DataPairingConfigSchema":
        if self.disjoint_subjects and not self.unpaired_training:
            raise ValueError(
                "pairing.disjoint_subjects: true only has meaning with "
                "pairing.unpaired_training: true (paired training has no A/B pools to split)."
            )
        return self
