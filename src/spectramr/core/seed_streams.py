"""The closed catalogue of named random streams, and the seed sites that are not yet under it.

A stream is a name plus the facts that decide its seed: which root it derives from, whether data
ranks share it, and which scope keys it takes. ``core.seeding.derive_seed`` turns that into a number.
``migrated=False`` means the stream is declared and stamped but no production consumer draws from it
yet; the batch that moves the consumer flips the flag.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class SeedStream(StrEnum):
    SPLIT = "split"
    SPLIT_DRAW = "split_draw"
    FLOW_SYNTHETIC = "flow_synthetic"
    MASK = "mask"
    NOISE = "noise"
    SAMPLER = "sampler"
    TWIN_DEGRADATION = "twin_degradation"
    DATA_LOADER = "data_loader"
    DATA_WORKER = "data_worker"
    DATA_QUEUE = "data_queue"
    MODEL_INIT = "model_init"
    THETA_PRIOR = "theta_prior"
    DATA_SAMPLE = "data_sample"
    VALIDATION_DRAW = "validation_draw"
    HPO_STUDY = "hpo_study"
    HPO_TRIAL = "hpo_trial"
    STRATEGY_RNG = "strategy_rng"
    STRATEGY_SPLIT = "strategy_split"
    STREAM_RESUME = "stream_resume"
    ABLATION_AXES = "ablation_axes"
    ABLATION_SUBSET = "ablation_subset"
    DEGRADATION_AXIS = "degradation_axis"
    ESD_MIX = "esd_mix"
    MOTION_TRAJECTORY = "motion_trajectory"
    ULF_CORPUS = "ulf_corpus"
    MARKER_REALISATION = "marker_realisation"
    MARKER = "marker"
    CATALOGUE_DIAGONAL = "catalogue_diagonal"
    CATALOGUE_GARBLING = "catalogue_garbling"
    CATALOGUE_NUISANCE = "catalogue_nuisance"
    LINE_MASK = "line_mask"
    POWER_ITERATION = "power_iteration"
    RADEMACHER_PROBE = "rademacher_probe"
    ESD_PROBE = "esd_probe"
    QUALITY_MATCHING_FIT = "quality_matching_fit"
    SPECTRA_TTA_SPLIT = "spectra_tta_split"
    GROUP_SAMPLER = "group_sampler"
    SAMPLER_ORDER = "sampler_order"
    INFERENCE_DRAW = "inference_draw"
    SCANNER_TWIN_PATIENT = "scanner_twin_patient"
    SCANNER_TWIN_CONDITION = "scanner_twin_condition"
    SCANNER_TWIN_SCHEDULE = "scanner_twin_schedule"
    MIXED_ORDER = "mixed_order"
    SIMULATED_INPUT = "simulated_input"


class Root(StrEnum):
    MASTER = "master"
    SPLIT = "split"


class RankClass(StrEnum):
    SHARED = "shared"
    PER_DATA_RANK = "per_data_rank"


@dataclass(frozen=True)
class StreamSpec:
    root: Root
    rank: RankClass
    scope: tuple[str, ...]
    owner: str
    migrated: bool = False
    user_facing: bool = False
    #: ``run.seeds`` key that overrides this stream's root, when it is not the stream's own name.
    seeds_key: str | None = None
    #: Root a fixed-by-design stream keeps until the user pins ``run.seeds.<name>``. With no scope
    #: keys ``plan.stream`` returns it as is; with scope keys it is the hash root (identity at default).
    default: int | None = None

    @property
    def verbatim(self) -> bool:
        """A fixed-by-design stream with no scope keys: ``plan.stream`` returns its root as is."""
        return self.default is not None and not self.scope


_M, _S = Root.MASTER, Root.SPLIT
_SH, _PR = RankClass.SHARED, RankClass.PER_DATA_RANK

STREAM_SPECS: dict[SeedStream, StreamSpec] = {
    SeedStream.SPLIT: StreamSpec(_S, _SH, (), "train/val/test split builders", migrated=True),
    SeedStream.SPLIT_DRAW: StreamSpec(
        _S,
        _SH,
        ("purpose", "dataset"),
        "scoped split draws (few-shot subset, seeded partition), via SeedPlan.split_seed",
        migrated=True,
    ),
    SeedStream.FLOW_SYNTHETIC: StreamSpec(
        _S,
        _SH,
        ("split", "subject"),
        "flow_synthetic phantoms, masks and noise",
        migrated=True,
        user_facing=True,
        default=0,
    ),
    SeedStream.MASK: StreamSpec(
        _M, _SH, ("purpose",), "k-space mask cascade seed", migrated=True, user_facing=True
    ),
    SeedStream.NOISE: StreamSpec(
        _M, _PR, (), "added-noise draws (B3)", migrated=True, user_facing=True
    ),
    SeedStream.SAMPLER: StreamSpec(
        _M, _SH, (), "field cold-diffusion sampler (B3)", migrated=True, user_facing=True
    ),
    SeedStream.TWIN_DEGRADATION: StreamSpec(
        _M, _PR, ("call",), "digital-twin degradation (B3)", migrated=True, user_facing=True
    ),
    SeedStream.DATA_LOADER: StreamSpec(
        _M, _PR, ("role",), "DataLoader shuffling generator", migrated=True
    ),
    SeedStream.DATA_WORKER: StreamSpec(
        _M, _PR, ("worker", "base_seed"), "DataLoader worker_init_fn", migrated=True
    ),
    SeedStream.DATA_QUEUE: StreamSpec(
        _M, _PR, ("kind", "index"), "patch-queue subject passes and refills", migrated=True
    ),
    SeedStream.MODEL_INIT: StreamSpec(
        _M, _SH, (), "model.initialization weights, identical on every rank", migrated=True
    ),
    SeedStream.THETA_PRIOR: StreamSpec(
        _M, _SH, ("iteration",), "digital-twin theta-prior draw of one training step", migrated=True
    ),
    SeedStream.DATA_SAMPLE: StreamSpec(
        _M, _SH, ("key",), "per-sample transform and repeat-mask draws", migrated=True
    ),
    SeedStream.VALIDATION_DRAW: StreamSpec(
        _S,
        _SH,
        ("component", "batch"),
        "fixed validation-time draws and masks, one stream on the split root (B4)",
        migrated=True,
        user_facing=True,
        seeds_key="validation",
    ),
    SeedStream.HPO_STUDY: StreamSpec(
        _M, _SH, ("trials_before",), "HPO study sampler (B4)", migrated=True, user_facing=True
    ),
    SeedStream.HPO_TRIAL: StreamSpec(
        _M, _SH, ("trial",), "HPO per-trial run.seed (B4)", migrated=True
    ),
    SeedStream.STRATEGY_RNG: StreamSpec(
        _M, _PR, ("component",), "strategy-owned checkpointed generators (B4)", migrated=True
    ),
    SeedStream.STRATEGY_SPLIT: StreamSpec(
        _S, _PR, ("component",), "strategy-owned self-supervised split generators (B4)", True
    ),
    SeedStream.STREAM_RESUME: StreamSpec(
        _M, _PR, ("component",), "rank>0 stream reseed after a resume (B4)", migrated=True
    ),
    SeedStream.ABLATION_AXES: StreamSpec(
        _M, _SH, (), "random-mode ablation axis sampling (B4)", migrated=True
    ),
    SeedStream.ABLATION_SUBSET: StreamSpec(
        _S, _SH, (), "ablation data-fraction subject shuffle (B4)", migrated=True
    ),
    SeedStream.DEGRADATION_AXIS: StreamSpec(
        _M, _SH, ("axis",), "registry degradation axes (B3)", migrated=True
    ),
    SeedStream.GROUP_SAMPLER: StreamSpec(
        _M, _SH, ("epoch",), "group-balanced sampler draw order, shared by the data ranks (B5)", True
    ),
    SeedStream.SAMPLER_ORDER: StreamSpec(
        _M, _SH, ("kind",), "epoch shuffle of the train sampler, shared by the data ranks", migrated=True
    ),
    SeedStream.INFERENCE_DRAW: StreamSpec(
        _M, _SH, ("file_id", "slice"), "diffusion inference draws per served slice", migrated=True
    ),
    SeedStream.SCANNER_TWIN_PATIENT: StreamSpec(
        _S, _SH, ("split", "class", "index"),
        "simulated patients of the scanner twin", migrated=True
    ),
    SeedStream.SCANNER_TWIN_CONDITION: StreamSpec(
        _M, _SH, ("epoch", "item"),
        "mask, B0, B1 and noise of one simulated scan", migrated=True
    ),
    SeedStream.SCANNER_TWIN_SCHEDULE: StreamSpec(
        _M, _SH, ("epoch",), "condition schedule of one epoch, shared by the data ranks", True
    ),
    SeedStream.SIMULATED_INPUT: StreamSpec(
        _M, _SH, ("rank", "batch"), "simulated inputs of one real batch of a mixed run", migrated=True
    ),
    SeedStream.MIXED_ORDER: StreamSpec(
        _M, _SH, ("epoch",), "order of real and simulated batches, shared by the data ranks", True
    ),
    SeedStream.ESD_MIX: StreamSpec(_M, _SH, ("salt",), "ESD ranker nuisance draws (B3)", migrated=True),
    SeedStream.MOTION_TRAJECTORY: StreamSpec(
        _M, _SH, ("trajectory",), "fixed motion-meta trajectory (B3)", migrated=True
    ),
    SeedStream.MARKER_REALISATION: StreamSpec(
        _M, _SH, ("family", "epoch", "ordinal"), "per-sample fiducial lattices (B3)", migrated=True
    ),
    SeedStream.ULF_CORPUS: StreamSpec(
        _S, _SH, ("file_id",), "synthetic ULF corpus volumes (B3)", migrated=True
    ),
    **{
        stream: StreamSpec(_S, _SH, (), owner, migrated=True, user_facing=True, default=value)
        for stream, owner, value in (
            (SeedStream.MARKER, "fixed fiducial lattice (B3)", 0),
            (SeedStream.CATALOGUE_DIAGONAL, "diagonal catalogue linearity probe (B3)", 1234),
            (SeedStream.CATALOGUE_GARBLING, "garbling catalogue linearity probe (B3)", 2468),
            (SeedStream.CATALOGUE_NUISANCE, "nuisance catalogue linearity probe (B3)", 4321),
            (SeedStream.LINE_MASK, "line-mask outer draw, offset by line count (B3)", 1234),
            (SeedStream.POWER_ITERATION, "NUFFT Gram power iteration (B3)", 0),
            (SeedStream.RADEMACHER_PROBE, "unobservable-error Rademacher probe (B3)", 0),
            (SeedStream.ESD_PROBE, "ESD ranker probe (B3)", 0xC0FFEE),
            (SeedStream.QUALITY_MATCHING_FIT, "quality-matching chain fit (B3)", 0),
            (SeedStream.SPECTRA_TTA_SPLIT, "SpectraTTA fixed early-stop set Gamma (B5)", 0),
        )
    },
}

#: Schema field ("Class.field") -> the stream it is retired into, or "master" for run.seed itself.
SEED_FIELD_BINDINGS: dict[str, str] = {
    "RunConfigSchema.seed": "master",
    "SubvoxelRegistrationConfig.marker_seed": "marker",  # deprecated alias, kept: 24 arms set it
    "MotionConfig.fixed_trajectory_seed": "motion_trajectory",  # mode selector + stream key
    "SpectraTTAConfig.split_seed": "spectra_tta_split",  # deprecated alias, unset keeps 0
    # An explicit value is used as is; unset derives SeedPlan.split_seed("few_shot", dataset_type).
    "FewShotConfigSchema.seed": "split_draw",
    "StressSpecSchema.seed": "master",  # written into run.seed of every pass
    # Used as is by the component: an operation's own master seed.
    **{
        f"{cls}.seed": "master"
        for cls in (
            "DiceRiskReport",
            "EquivarianceConformalOpConfig",
            "EquivarianceConformalReport",
            "PACBayesOpConfig",
            "PACBayesReport",
            "PhysResidualConformalOpConfig",
            "PhysResidualConformalReport",
            "R1ConformalOpConfig",
            "R1ConformalReport",
            "R2CHDOpConfig",
            "R2CHDReport",
        )
    },
}

@dataclass(frozen=True)
class UncontrolledField:
    reason: str
    #: ``run.seeds`` key that replaces the field, or None when no stream can take its place.
    seeds_key: str | None


#: Schema fields that name a seed the handler does not control; ``run.seeds.strict`` refuses an arm that sets one.
UNCONTROLLED_SEED_FIELDS: dict[str, UncontrolledField] = {
    "AccelerationConfigSchema.mask_seed": UncontrolledField(
        "deprecated alias of run.seeds.mask (486 arms): the declared value seeds the cascade as is, "
        "while run.seeds.mask hashes it, so migrating changes the draws",
        "mask",
    ),
    **{
        f"{cls}.split_seed": UncontrolledField(
            "strategy-local split root (44 arms, default 0): run.seeds.split also roots the data "
            "splits and the other split streams, so migrating changes the held-out sets",
            None,
        )
        for cls in (
            "AmbientTrainingConfigSchema",
            "SSDUTrainingConfigSchema",
            "TrainingConfigEquivariantImaging",
        )
    },
}

#: Declared-uncontrolled code sites, "<path>::<function>" -> reason; stamped in provenance.
_CLINICAL = "src/spectramr/core/metrics/meta_evaluation/rankers/clinical.py"
_RANKER = "explicit seed argument of a Sim2Rank ranker (default 0), not a run stream"
UNCONTROLLED: dict[str, str] = {
    f"{_CLINICAL}::{fn}": _RANKER
    for fn in ("_sample_pairs", "_cross_fit_regression", "_gcm_permutation_pvalue",
               "_crossfit_isotonic_quality")
}


#: ``kind`` scope of ``SAMPLER_ORDER``: a 1-rank run and the same run sharded across ranks permute
#: alike before the shard is cut.
SAMPLER_KIND_RESUMABLE = "resumable"
SAMPLER_KIND_VOLUME = "volume_blocked"
