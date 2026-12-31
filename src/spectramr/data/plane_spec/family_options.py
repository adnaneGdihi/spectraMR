"""The ``DatasetIndex`` family and options of the PDE, M4Raw-triplet, oracle-bSSFP, flow and
synthetic routes, from config alone.

PDE and the triplet pick their Rust family from the config (``pde_problem``;
``raw_repetition_root``), so each derivation returns the family with the options; a member of a
kind (the triplet, oracle bSSFP) leads its options with the picking option. The dataset
instantiator, the plane shells and ``build_plane_spec`` call these functions, so a route's
refusals arrive at spec time; the option order is the index's (its digest depends on it).
"""

from __future__ import annotations

import inspect
from typing import Any

from spectramr.data.precision import PrecisionPlan, precision_options
from spectramr.data.staging.plane_sources import (
    PLANE_SOURCES,
    RAW_REPETITION_TRIPLETS,
    PlaneSource,
)

#: ``make_pde_dataset``'s problems and the Rust family that generates each.
PDE_FAMILIES = {"burgers_1d": "pde_burgers", "darcy_2d": "pde_darcy"}


def pde_run_seed(plan: Any) -> int:
    """The integer the PDE families take as their ``run_seed`` option (spectramr_io's name): the
    split root ``plan.split_seed()`` (``run.seeds.split``), so the train and validation draws hold
    still across ``run.seed`` like the file-backed splits. Every item seed hashes it under the
    ``data_sample`` stream name (``index.pde_seed.pde_sample_seed``)."""
    return int(plan.split_seed())


def pde_seed_stamp(plan: Any) -> dict[str, Any]:
    """``data_split.synthetic_draws`` of a PDE build: the root the item seeds hash under."""
    return {
        "root": "split",
        "root_seed": pde_run_seed(plan),
        "stream": "data_sample",
        "scope": "pde_synthetic|<problem>|<split>|<i>",
    }


def pde_split(data: Any, *, validation: bool, run_seed: int) -> dict[str, Any]:
    """``problem``, ``n_samples``, ``resolution``, ``run_seed`` and ``split`` of one split: the
    problem defaults to ``burgers_1d``, the count to ``num_synthetic_samples`` (1000; a tenth on
    the validation side) and the resolution to ``patch_size[0]`` (64). The split name keys every
    item seed, so the two splits share no draw."""
    from spectramr.data.plane_spec.patch_plan import declared_patch_size

    n_train = data.sampling.num_synthetic_samples or 1000
    patch = declared_patch_size(data.sampling, "this synthetic dataset")
    return {
        "problem": getattr(data, "pde_problem", None) or "burgers_1d",
        "n_samples": max(1, n_train // 10) if validation else n_train,
        "resolution": int(patch[0]) if patch and len(patch) >= 1 else 64,
        "run_seed": int(run_seed),
        "split": "val" if validation else "train",
    }


def burgers_options(
    *,
    resolution: int,
    nu: float,
    final_time: float,
    run_seed: int,
    split: str,
    precision: PrecisionPlan,
) -> list[tuple[str, Any]]:
    """``pde_burgers``: the owner's field (length scale 0.05, smoothness 4) and 500 steps."""
    return [
        ("resolution", int(resolution)),
        ("length_scale", 0.05),
        ("smoothness", 4.0),
        ("nu", float(nu)),
        ("final_time", float(final_time)),
        ("n_steps", 500),
        ("run_seed", int(run_seed)),
        ("split", str(split)),
        *precision_options(precision),
    ]


def darcy_options(
    *,
    resolution: int,
    length_scale: float,
    f_const: float,
    run_seed: int,
    split: str,
    precision: PrecisionPlan,
) -> list[tuple[str, Any]]:
    """``pde_darcy``: the owner's permeability field (smoothness 4) and forcing."""
    return [
        ("resolution", int(resolution)),
        ("length_scale", float(length_scale)),
        ("smoothness", 4.0),
        ("f_const", float(f_const)),
        ("run_seed", int(run_seed)),
        ("split", str(split)),
        *precision_options(precision),
    ]


def pde_options(
    problem: str, *, resolution: int, run_seed: int, split: str, precision: PrecisionPlan
) -> tuple[str, list[tuple[str, Any]]]:
    """The family and options of ``make_pde_dataset(problem, n, resolution, run_seed=, split=)``:
    the plane datasets' constructor defaults for every other argument, as the instantiator passes none."""
    from spectramr.data.plane.datasets.burgers import BurgersDataset
    from spectramr.data.plane.datasets.darcy import DarcyDataset

    if problem not in PDE_FAMILIES:
        raise ValueError(f"Unknown PDE problem {problem!r}. Available: burgers_1d, darcy_2d.")
    cls = BurgersDataset if problem == "burgers_1d" else DarcyDataset
    default = {n: p.default for n, p in inspect.signature(cls.__init__).parameters.items()}
    common = {
        "resolution": resolution,
        "run_seed": run_seed,
        "split": split,
        "precision": precision,
    }
    if problem == "burgers_1d":
        return PDE_FAMILIES[problem], burgers_options(
            nu=default["nu"], final_time=default["T"], **common
        )
    return PDE_FAMILIES[problem], darcy_options(
        length_scale=default["length_scale"], f_const=default["f_const"], **common
    )


def pde_split_options(
    data: Any, *, validation: bool, precision: PrecisionPlan, run_seed: int
) -> tuple[str, list[tuple[str, Any]]]:
    """The family and options of one PDE split, as the instantiator builds it."""
    split = pde_split(data, validation=validation, run_seed=run_seed)
    return pde_options(
        split["problem"],
        resolution=split["resolution"],
        run_seed=split["run_seed"],
        split=split["split"],
        precision=precision,
    )


def m4raw_triplet_source(data: Any) -> PlaneSource:
    """``RAW_REPETITION_TRIPLETS`` when raw repetitions are declared, else the route's source."""
    block = getattr(data, "m4raw_triplet", None)
    if block is None:
        raise ValueError("dataset_type 'm4raw_triplet' requires a data.m4raw_triplet block")
    if block.raw_repetition_root is None:
        return PLANE_SOURCES["m4raw_triplet"]
    if block.contrastive_views:
        raise ValueError(
            "data.m4raw_triplet.contrastive_views is served from the NEX averages; "
            "unset raw_repetition_root"
        )
    return RAW_REPETITION_TRIPLETS


def m4raw_triplet_views(data: Any, *, deterministic: bool) -> Any:
    """The split's ``ContrastiveViews`` (fixed on the validation side), or None."""
    from spectramr.data.plane_spec.contrastive_views import ContrastiveViews

    if not data.m4raw_triplet.contrastive_views:
        return None
    mc = data.multi_contrast
    return ContrastiveViews(
        mc.contrast_map, positive=mc.positive_sampling, deterministic=deterministic
    )


def m4raw_triplet_options(views: Any, precision: PrecisionPlan) -> list[tuple[str, Any]]:
    """``m4raw_triplet``: the views drawn, fixed or absent, and the contrast ids they carry."""
    options = precision_options(precision)
    if views is None:
        return [*options, ("views", "none")]
    return [
        *options,
        ("views", "fixed" if views.deterministic else "drawn"),
        ("contrast_ids", [int(v) for v in views.ids]),
    ]


def m4raw_repetition_triplet_options(
    deterministic: bool, precision: PrecisionPlan
) -> list[tuple[str, Any]]:
    """``m4raw_repetition_triplet``: the first repetition pair, or a drawn one in training."""
    return [("pairs", "first" if deterministic else "drawn"), *precision_options(precision)]


def m4raw_triplet_split(
    data: Any, *, validation: bool, precision: PrecisionPlan
) -> tuple[str, list[tuple[str, Any]]]:
    """The family and options of one triplet split, as the instantiator builds it."""
    source = m4raw_triplet_source(data)
    if source == RAW_REPETITION_TRIPLETS:
        return source.kind, source.options(m4raw_repetition_triplet_options(validation, precision))
    views = m4raw_triplet_views(data, deterministic=validation)
    return source.kind, source.options(m4raw_triplet_options(views, precision))


def oracle_bssfp_block(data: Any) -> Any:
    """``data.oracle_bssfp``, refused unless enabled."""
    block = getattr(data, "oracle_bssfp", None)
    if block is None or not block.enabled:
        raise ValueError("dataset_type='oracle_bssfp' requires data.oracle_bssfp.enabled=true.")
    return block


def oracle_bssfp_split(
    data: Any, *, validation: bool, precision: PrecisionPlan
) -> tuple[str, list[tuple[str, Any]]]:
    oracle_bssfp_block(data)
    source = PLANE_SOURCES["oracle_bssfp"]
    return source.kind, source.options(precision_options(precision))


def flow_synthetic_blocks(data: Any) -> tuple[Any, Any]:
    """``(data.flow_synthetic, data.phase_contrast)``, refused when off, or when an index or an
    augmentation would be ignored."""
    block, pc = data.flow_synthetic, data.phase_contrast
    if not block.enabled:
        raise ValueError("dataset_type 'flow_synthetic' requires data.flow_synthetic.enabled: true")
    if not pc.enabled:
        raise ValueError(
            "dataset_type 'flow_synthetic' reads venc and the encoding scheme from "
            "data.phase_contrast; set data.phase_contrast.enabled: true"
        )
    if pc.encoding_scheme != "four_point_reference":
        raise ValueError(
            "dataset_type 'flow_synthetic' encodes four_point_reference; "
            f"data.phase_contrast.encoding_scheme: {pc.encoding_scheme} is served by scanner_twin"
        )
    declared = [
        f"data.source.{name}"
        for name in ("index_path", "validation_index_path", "test_index_path")
        if getattr(data.source, name, None)
    ]
    if declared:
        raise ValueError(
            f"flow_synthetic draws its subjects from run.seeds.flow_synthetic and reads no "
            f"index; {declared} would be ignored, and a held-out test pass would score the "
            "validation phantoms. Remove them."
        )
    if data.augmentation.enabled:
        raise ValueError(
            "data.augmentation is enabled, but flow_synthetic emits k-space dicts that no "
            "image-domain augmentation reads; disable it rather than leave it inert"
        )
    return block, pc


def flow_synthetic_pair(dataset_cls: Any, data: Any, plan: Any) -> tuple[Any, Any]:
    """``(train, val)`` phantom datasets of ``dataset_cls``, drawn from the ``SeedPlan`` ``plan``."""
    block, pc = flow_synthetic_blocks(data)
    train, val = (
        dataset_cls(block, pc.venc, pc.encoding_scheme, split, plan) for split in ("train", "val")
    )
    return train, val


def flow_synthetic_options(
    block: Any, venc: float, encoding_scheme: str, split: str
) -> list[tuple[str, Any]]:
    """``flow_synthetic``: the phantom, sampling and encoding of one split (no precision pair)."""
    return [
        ("grid", [int(n) for n in block.grid]),
        ("voxel_size_mm", [float(h) for h in block.voxel_size_mm]),
        ("frames", int(block.frames)),
        ("coils", int(block.coils)),
        ("vessels", int(block.vessels)),
        ("peak_velocity", float(block.peak_velocity)),
        ("background_order", int(block.background_order)),
        ("background_amplitude", float(block.background_amplitude)),
        ("noise_std", float(block.noise_std)),
        ("acceleration", float(block.acceleration)),
        ("center_fraction", float(block.center_fraction)),
        ("sampling_pattern", str(block.sampling_pattern)),
        ("sampling_sigma", float(block.sampling_sigma)),
        ("venc", float(venc)),
        ("encoding_scheme", str(encoding_scheme)),
        ("split", str(split)),
    ]


def flow_synthetic_split(
    data: Any, *, validation: bool, precision: PrecisionPlan
) -> tuple[str, list[tuple[str, Any]]]:
    block, pc = flow_synthetic_blocks(data)
    split = "val" if validation else "train"
    return "flow_synthetic", flow_synthetic_options(block, pc.venc, pc.encoding_scheme, split)
