"""The inference loader: the validation pipeline pointed at the synthesized input index.

Inference over files no manifest lists runs through the same director as validation, so the
transforms, the pre-model chain and the normalisation are the ones the arm was trained with.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spectramr.data.normalization.kspace_spec import KSpaceNormalizationSpec
from spectramr.infrastructure.builders.directors.test_split import UNCAPPED_LOADER

INPUT_SAMPLING: tuple[str, ...] = ("retrospective", "acquired")

#: Registry transforms that mask the input inside the val chain (the loader's own undersampling
#: is separate). An acquired input already carries its acquisition, so none of them may run.
MASKING_TRANSFORMS: tuple[str, ...] = ("complementary_rep_masking",)


def declared_input_sampling(config: Any) -> str:
    """``data.modes.infer.input_sampling``; raises when absent, because it selects the chain."""
    mode = config.data.modes.infer if config.data.modes is not None else None
    value = None if mode is None else mode.input_sampling
    if value is None:
        raise ValueError(
            "Inference through the director needs data.modes.infer.input_sampling: "
            f"one of {list(INPUT_SAMPLING)}. retrospective = the input is fully sampled and "
            "undersampled by the val chain; acquired = the mask is in the file and there is "
            "no target."
        )
    return value


def _effective_acceleration(config: Any) -> float:
    block = getattr(config, "undersampling", None)
    return 1.0 if block is None else float(block.base_acceleration)


def masking_transforms(config: Any) -> list[str]:
    """The arm's declared transforms that mask the input, in declaration order."""
    processing = getattr(config.data, "processing", None)
    entries = [] if processing is None else (processing.transforms or [])
    return [t.name for t in entries if t.name in MASKING_TRANSFORMS]


def _check_against_chain(config: Any, sampling: str) -> None:
    from spectramr.config.schemas.loader_mask_rules import loader_masks_lines

    masks = loader_masks_lines(_effective_acceleration(config)) or bool(masking_transforms(config))
    if sampling == "retrospective" and not masks:
        raise ValueError(
            "input_sampling='retrospective' needs the val chain to undersample the input, but "
            "this arm declares no undersampling factor above 1 and no masking transform. "
            "Declare undersampling.base_acceleration, or use input_sampling='acquired'."
        )
    if sampling == "acquired":
        # Deployment holds only the input: a target-declared scale raises here, not mid-run.
        KSpaceNormalizationSpec.from_data_config(config.data).select_reference(
            ("input",), deployed=True
        )


def _unmasked_undersampling(block: Any) -> Any:
    """The undersampling block with every mask switched off; the copy only, never the model's."""
    # The loader mask is the pattern's only reader, and the chain refuses a pattern without it.
    return block.model_copy(
        update={
            "base_acceleration": 1.0,
            "max_acceleration": 1.0,
            "enable_dynamic_mask": False,
            "sampling_pattern": None,
        }
    )


def _unmasked_processing(config: Any) -> Any:
    """``data.processing`` without its masking transforms; the copy only."""
    processing = config.data.processing
    kept = [t for t in (processing.transforms or []) if t.name not in MASKING_TRANSFORMS]
    return processing.model_copy(update={"transforms": kept})


def _refuse_retrospective_degradation(config: Any) -> None:
    """Raise where the val chain would still undersample or degrade an acquired file."""
    from spectramr.infrastructure.physics.trajectories import NON_CARTESIAN_TRAJECTORIES

    physics = getattr(config, "physics", None)
    if physics is not None and bool(physics.digital_twin.apply_as_transform):
        raise ValueError(
            "physics.digital_twin.apply_as_transform degrades the input in the val chain, and "
            "input_sampling='acquired' serves a scan the scanner already undersampled. Turn "
            "the twin transform off for inference, or use input_sampling='retrospective'."
        )
    trajectory = config.data.trajectory
    if trajectory in NON_CARTESIAN_TRAJECTORIES:
        raise ValueError(
            f"data.trajectory={trajectory!r} simulates a non-Cartesian acquisition of the input, "
            "and input_sampling='acquired' serves a scan the scanner already acquired. Use "
            "input_sampling='retrospective' for a simulated trajectory."
        )


def config_for_inference(
    config: Any, index_path: str | Path, read_as: str | None = None
) -> Any:
    """A copy of ``config`` whose input index (both halves) is the synthesized ``index_path``.

    The director always builds a training half too, so it is pointed at the same index: an
    inference pass never reads a training or validation manifest. Caps, test-split settings
    and validation workers are cleared so every input is served in-process.

    For ``acquired`` inputs the copy's undersampling is switched off, so the val chain serves the
    file's own lines. The copy goes to the director only: the model and the strategy are built
    from ``config``, so their acceleration is unchanged. ``read_as`` is the dataset type of the
    index, where the inputs are of another format than the arm's training data.

    ``data.coils.keep_measurement`` rides along on ``retrospective`` inputs: the inferred files
    are served as validation scans, so ``data.coil_maps_root`` must hold their maps (the
    dataset refuses a missing file when it is built), and the same holds for a held-out test
    pass, whose index replaces the validation one. On ``acquired`` inputs the copy carries
    ``keep_measurement: acquired`` instead: ``y`` is the file's own k-space and the mask its
    acquired phase-encode lines (:class:`~spectramr.data.plane.project.acquired_measurement.AcquiredMeasurement`).

    Raises:
        ValueError: ``input_sampling`` is undeclared, or does not match the arm's val chain,
            or the arm would degrade an ``acquired`` input a second time.
    """
    sampling = declared_input_sampling(config)
    _check_against_chain(config, sampling)
    keep = config.data.coils.keep_measurement
    if sampling == "retrospective" and keep == "acquired":
        raise ValueError(
            "data.coils.keep_measurement: acquired reads the measurement off an acquired file; "
            "input_sampling='retrospective' masks a fully sampled one. Declare validation."
        )
    if sampling == "acquired":
        _refuse_retrospective_degradation(config)
    index = str(index_path)
    source = config.data.source.model_copy(
        update={
            "index_path": index,
            "validation_index_path": index,
            "test_index_path": None,
            "paired_manifest_path": None,
        }
    )
    split = config.data.split.model_copy(update={"max_val_subjects": None})
    # One walk of the inputs: a node-local copy buys nothing, and the coverage check compares
    # the served paths with the inputs the index lists.
    staging = config.data.staging.model_copy(update={"mode": "off"})
    data = config.data.model_copy(
        update={"source": source, "split": split, "enable_test_split": False, "staging": staging}
    )
    dataset_type = str(getattr(data.dataset_type, "value", data.dataset_type))
    if read_as is not None:
        if sampling != "acquired":
            raise ValueError(
                f"data.dataset_type: {dataset_type} infers with input_sampling: acquired."
            )
        # The contrast filter reads file names, which an input chooses freely, and the slice view
        # of training hides which files are served: a 2-D arm is fed the volume slice by slice.
        any_name = {"contrasts": None, "target_contrasts": None}
        data = data.model_copy(
            update={
                "dataset_type": read_as,
                "pairing": data.pairing.model_copy(update=any_name),
                "sampling": data.sampling.model_copy(update={"enable_slice_2d": False}),
            }
        )
    update: dict[str, Any] = {"data": data}
    if sampling == "acquired":
        # The file is the measurement: masking it again would be a second undersampling.
        if getattr(config, "undersampling", None) is not None:
            update["undersampling"] = _unmasked_undersampling(config.undersampling)
        if masking_transforms(config):
            data = data.model_copy(update={"processing": _unmasked_processing(config)})
            update["data"] = data
        if keep == "validation":
            coils = config.data.coils.model_copy(update={"keep_measurement": "acquired"})
            update["data"] = data.model_copy(update={"coils": coils})
    validation = getattr(config, "validation", None)
    if validation is not None:
        # One in-process pass: a worker fan-out buys nothing for a single walk of the inputs.
        loader = validation.loader.model_copy(update={**UNCAPPED_LOADER, "num_workers": 0})
        update["validation"] = validation.model_copy(update={"loader": loader})
    return config.model_copy(update=update)


__all__ = ["INPUT_SAMPLING", "config_for_inference", "declared_input_sampling"]
