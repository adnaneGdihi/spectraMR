"""The ``DatasetIndex`` options a plane dataset passes, derived from config alone.

Native-free on purpose: ``build_plane_spec`` imports this module, and the plane package it
would otherwise reach loads the Rust extension.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from spectramr.data.plane_spec.coil_plan import CoilPlan
from spectramr.data.plane_spec.errors import SVD_CHAIN_OWNED_MESSAGE
from spectramr.data.precision import PrecisionPlan, precision_options


def fastmri_options(
    coil_plan: CoilPlan | None,
    coil_processing_mode: str,
    *,
    maps: bool,
    rss_volume_pairing: str,
    precision: PrecisionPlan,
    inert: Mapping[str, Any],
    domain_mix: str,
    image_domain_crop_or_pad: tuple[int, int] | None,
) -> tuple[str, list[tuple[str, Any]]]:
    """The coil mode a fastMRI dataset serves and the ``DatasetIndex`` options it passes, among
    them the ``head.CoilCombineTransform.*`` options of the coil stage the source row mounts at
    the head of every item (``datasets/specs_files.rs``): the mode, its axes and the RSS pairing.
    The stage reads ``precision`` and ``compute`` from the dataset's own options, and the row pins
    the rest (the mount, the keys, the real-input rule).

    The one owner: the constructor and ``build_plane_spec`` both call it. A block's legacy mode
    wins; a composable plan serves ``composable`` with its three axes; SVD and GCC raise; then a
    chain-owned option in ``inert`` that nothing would read raises (``refuse_inert_chain_options``).
    ``domain_mix`` (``data.domain.file_mix``) is passed unless it is ``refuse``, Rust's reading of
    an absent option, so a refusing index keeps its bytes; Rust parses it and refuses a mixed file
    list under ``refuse``. ``image_domain_crop_or_pad`` (``data.processing``) is passed only when
    declared: Rust resizes the k-space through its image before the coil head.
    """
    inert_mode = coil_plan.block_mode if coil_plan is not None else coil_processing_mode
    plan_axes: list[tuple[str, Any]] = []
    if coil_plan is not None and coil_plan.block_mode is not None:
        coil_processing_mode = coil_plan.block_mode
    elif coil_plan is not None:
        compression, combine, domain, channels = coil_plan.axes
        if compression == "svd":
            raise ValueError(SVD_CHAIN_OWNED_MESSAGE)
        if compression == "gcc":
            raise NotImplementedError(
                "physics.coil_processing.compression.method='gcc' not implemented"
            )
        coil_processing_mode = "composable"
        plan_axes = [("combine", combine), ("domain", domain), ("channels", channels)]
    refuse_inert_chain_options("UniversalMRIDataset", coil_mode=inert_mode, **inert)
    options: list[tuple[str, Any]] = [*precision_options(precision)]
    if maps:
        options.append(("coil_maps", True))
    if domain_mix != "refuse":
        options.append(("domain_mix", domain_mix))
    if image_domain_crop_or_pad is not None:
        options.append(("image_domain_crop_or_pad", list(image_domain_crop_or_pad)))
    head = {"method": coil_processing_mode, **dict(plan_axes), "pairing": rss_volume_pairing}
    options += [(f"head.CoilCombineTransform.{k}", v) for k, v in head.items()]
    return coil_processing_mode, options


def refuse_inert_chain_options(
    owner_name: str,
    normalize_kspace: bool,
    coil_mode: str,
    *,
    kspace_percentile: float,
    log_scaling: bool,
    num_virtual_coils: int,
    svd_calibration_lines: int | None = None,
    svd_mode: bool = True,
) -> None:
    """The chain owns these four (the owners store them and never read them): normalization is
    ``KSpaceNormalizationTransform``'s, SVD compression the chain's. A value that differs from the
    default where the chain does not apply it would be ignored, so it raises. ``svd_mode=False``:
    the dataset has no SVD coil mode, so the message does not offer one."""
    if not normalize_kspace:
        for name, value, default in (
            ("kspace_percentile", kspace_percentile, 0.99),
            ("log_scaling", log_scaling, False),
        ):
            if value != default:
                raise ValueError(
                    f"[{owner_name}] {name}={value!r} with normalize_kspace=False: "
                    "the chain's KSpaceNormalizationTransform applies it only when "
                    "normalization is on, so nothing would read it."
                )
    if coil_mode == "svd":
        return
    for name, value, default in (
        ("num_virtual_coils", num_virtual_coils, 4),
        ("svd_calibration_lines", svd_calibration_lines, None),
    ):
        if value != default:
            if not svd_mode:
                raise ValueError(
                    f"[{owner_name}] {name}={value!r}: no coil mode of this dataset "
                    "compresses coils, so nothing would read it."
                )
            raise ValueError(
                f"[{owner_name}] {name}={value!r} with coil mode {coil_mode!r}: only the "
                "chain's SVD compression (coil mode 'svd') reads it."
            )


def cine_options(temporal: Any, *, precision: PrecisionPlan) -> list[tuple[str, Any]]:
    """The ``DatasetIndex`` options of a ``CineMRIDataset`` from ``data.temporal``; the shell and
    the spec both call it."""
    if not temporal.enabled:
        raise ValueError("CineMRIDataset requires temporal_config.enabled=True.")
    total = temporal.total_frames
    return [
        ("frame_axis", int(temporal.frame_axis)),
        ("total_frames", None if total is None else int(total)),
        ("target_source", temporal.target_source),
        *precision_options(precision),
    ]


def contrast_aware_options(
    *, skip_nan_samples: bool, precision: PrecisionPlan
) -> list[tuple[str, Any]]:
    """The ``DatasetIndex`` options of a ``ContrastAwarePairedDataset``; shell and spec call it."""
    return [*precision_options(precision), ("skip_nan_samples", bool(skip_nan_samples))]


def unpaired_options(*, max_skip_attempts: int, precision: PrecisionPlan) -> list[tuple[str, Any]]:
    """The ``DatasetIndex`` options of an ``UnpairedDomainDataset``; shell and spec call it."""
    return [("max_skip_attempts", int(max_skip_attempts)), *precision_options(precision)]


def quantitative_options(quantitative: Any, *, precision: PrecisionPlan) -> list[tuple[str, Any]]:
    """The ``DatasetIndex`` options of a ``QuantitativeMapDataset`` from ``data.quantitative``, with
    the owner's constructor refusals; the shell and the spec both call it."""
    if not quantitative.enabled:
        raise ValueError("QuantitativeMapDataset requires quantitative_config.enabled=True.")
    if not quantitative.target_maps:
        raise ValueError(
            "QuantitativeMapDataset requires at least one entry in "
            "quantitative_config.target_maps (e.g. ['t1', 't2', 'pd'])."
        )
    return [
        ("target_maps", [str(m) for m in quantitative.target_maps]),
        ("units", str(quantitative.units)),
        *precision_options(precision),
    ]


def preprocessed_options(
    *,
    task_type: Any,
    input_artifact: str | None,
    target_artifact: str | None,
    precision: PrecisionPlan,
) -> list[tuple[str, Any]]:
    """The ``DatasetIndex`` options of a ``PreprocessedMRIDataset``: the roles whose artifact is
    k-space, by ``PreprocessedIndex._artifact_names``; the shell and the spec both call it."""
    from types import SimpleNamespace

    from spectramr.data.index.preprocessed_index import PreprocessedIndex
    from spectramr.data.plane_spec.preprocessed_task import _KSPACE_ARTIFACT, TaskType

    names = PreprocessedIndex._artifact_names(
        SimpleNamespace(
            TASK_ARTIFACT_MAP=PreprocessedIndex.TASK_ARTIFACT_MAP,
            task_type=TaskType(task_type),
            input_artifact_override=input_artifact,
            target_artifact_override=target_artifact,
        )
    )
    roles = [r for r, a in zip(("input", "target"), names, strict=True) if a == _KSPACE_ARTIFACT]
    return [("kspace_roles", roles), *precision_options(precision)]
