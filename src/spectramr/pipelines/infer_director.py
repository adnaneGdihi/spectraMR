"""Inference through :class:`DataPipelineDirector`: the validation loader over the input files.

The loader owns the data handling: the val chain (its mask, its k-space normalization and its
channel layout), the ``pre_model`` chain and the ``post_model`` chain. The model's sampling
procedure stays with the inference strategy, reached through the caller's ``predict`` callable.
``spectramr infer`` is the only caller.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from spectramr.config.schemas.enums import SplitRole
from spectramr.core.volume_layout import fold_depth_into_batch
from spectramr.data.adapters.registry import PostModelContext
from spectramr.data.chain.normalization_plan import NormalizationPlan
from spectramr.data.plane.device_checks import discard
from spectramr.data.plane.writers.output_writer import OutputWriter
from spectramr.data.plane.writers.volume_assembler import VolumeAssembler
from spectramr.data.precision import require_device_lift_route
from spectramr.data.readers.dicom_volumes import DicomSource
from spectramr.data.staging.layout import source_of, stage_dir
from spectramr.infrastructure.builders.directors.data_pipeline_director import (
    DataPipelineDirector,
)
from spectramr.infrastructure.builders.directors.infer_split import (
    config_for_inference,
    declared_input_sampling,
)
from spectramr.infrastructure.builders.leaf.adapter_builders import (
    AdapterChainBuilder,
    apply_post_model,
    apply_pre_model,
)
from spectramr.infrastructure.calibration.ood_gate_runtime import OODGateRuntime
from spectramr.infrastructure.training.strategies.validation_windowing import chunk_size_of
from spectramr.models.blocks.noise_unit_encoding import network_input_is_scale_invariant
from spectramr.pipelines.infer_feed import batch_scale, model_feed, row_chunks, single, volume_id
from spectramr.pipelines.infer_index import written_index
from spectramr.pipelines.infer_measures import measured_channels, write_label_measures
from spectramr.pipelines.scan_inputs import (
    FOLDER,
    Input,
    import_scan_inputs,
    refuse_other_grid,
)
from spectramr.pipelines.training.loop.device_feed import open_feed, resolve_feed_depth

logger = logging.getLogger(__name__)

ABSENT = {"present": False}

#: Name of the index the route writes beside the outputs.
INDEX_NAME = "inference_index.json"


def normalization_owner(enabled: bool, strategy_inverts: bool) -> str | None:
    """Who normalizes k-space at infer and who inverts it; ``None`` when nothing is normalized."""
    if not enabled:
        return None
    return f"loader; inverted by {'strategy' if strategy_inverts else 'pipeline'}"

#: ``predict(model_input, batch) -> output``: the strategy's own forward (sampling loop included).
PredictFn = Callable[[torch.Tensor, Mapping[str, Any]], torch.Tensor]


def _served(index: Sequence[dict[str, Any]], staging: Any) -> set[tuple[str, str | None]]:
    """Every source file a served sample reads, resolved, with the volume of it a DICOM record
    names; a repetition group lists all its files.

    A record's paths are the manifest's relative paths joined onto its root, so they are resolved
    before they are compared with the resolved inputs. Under ``data.staging.mode: node_local`` the
    index names the node-local copies, which are mapped back to the files they were copied from.
    """
    read = [(p, rec.get("volume")) for rec in index for p in rec.get("paths") or [rec["primary_path"]]]
    if staging.mode != "off":
        stage = stage_dir(staging)
        read = [(source_of(stage, p), volume) for p, volume in read]
    return {(str(Path(p).resolve()), volume) for p, volume in read}


def run_infer_through_director(
    config: Any,
    input_paths: Sequence[str | Path],
    *,
    predict: PredictFn,
    output_dir: str | Path,
    device: torch.device,
    owns_normalization: bool = False,
    finalize: Callable[[torch.Tensor], torch.Tensor] | None = None,
    evaluator: Any = None,
    gate: OODGateRuntime | None = None,
) -> dict[str, Any]:
    """Predict every input volume through the director and write each one.

    Args:
        config: The arm's settings; ``data.modes.infer`` must declare ``input_sampling`` and
            ``output``.
        input_paths: The input files, one volume each.
        predict: The strategy's forward, ``(model_input, batch) -> output``. ``model_input`` is on
            ``device``, shaped by :func:`model_feed`: ``(D, C, H, W)`` slices of a volume under a
            2-D ``patch_size`` (at most ``validation.loader.chunk_size`` rows per call), the
            ``(1, C, H, W, D)`` volume under a 3-D one, or one slice. It is the ``pre_model``
            output, or for an ``owns_normalization`` strategy the loader-normalized k-space itself.
        output_dir: Where the index and the volumes are written.
        device: Where the forward pass runs. The caller resolves it (``compute_device``).
        owns_normalization: The strategy inverts the loader's normalization on its own output
            with the batch's ``kspace_scale`` (diffusion, cold diffusion), so the route does not
            invert it a second time.
        finalize: Applied to each slice of the prediction before it is written (the
            k-space-to-image transform for k-space outputs).
        evaluator: Optional; ``observe(case_id=, prediction=)`` is called once per written volume
            with the array the writer saved.
        gate: Optional OOD gate; it scores every slice, and a volume it rejects under
            ``abstain`` is discarded before anything is written.

    Returns:
        The written paths and the stamped provenance.

    Raises:
        ValueError: An input is not served, the output is undeclared, a batch is neither one
            slice nor one volume, or a ``pre_model`` chain meets a strategy that inverts its
            own output.
    """
    modes = config.data.modes
    if modes is not None and modes.infer is not None and modes.infer.sampler.type == "grid":
        raise ValueError(
            "data.modes.infer.sampler.type: grid is not served: spectramr infer feeds whole "
            "volumes and has no tiled forward. Remove the sampler block or set type: full."
        )
    sampling = declared_input_sampling(config)
    spec = NormalizationPlan.from_config(config).kspace
    if sampling == "acquired":
        # The val chain would measure the scale on the acquired, undersampled file.
        units = (getattr(config.model, "model_kwargs", None) or {}).get(
            "network_kspace_units", "none"
        )
        spec.refuse_undersampled_scale(
            network_scale_invariant=network_input_is_scale_invariant(units),
            where="infer with data.modes.infer.input_sampling: acquired",
        )
    mode = config.data.modes.infer
    if mode.output is None:
        raise ValueError("data.modes.infer.output is required to write the predictions.")
    measured = measured_channels(mode.output)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode.output.format == "dicom" and any(out_dir.rglob("*.dcm")):
        raise ValueError(f"{out_dir} already holds DICOM files, which are not overwritten.")
    scans = import_scan_inputs(config, input_paths, out_dir / FOLDER)
    with written_index(config, scans, out_dir / INDEX_NAME) as input_index:
        infer_cfg = config_for_inference(config, input_index.path, input_index.read_as)
        director = DataPipelineDirector(infer_cfg, torch.device(device))
        _, loader = director.build_dataloaders(
            num_workers=0,
            persistent_workers=False,
            val_batch_size=1,
            split_role=SplitRole.EVALUATION,
            val_only=True,
        )
    # The loader build applies data.precision; only from here does the active plan say half.
    require_device_lift_route("inference (spectramr infer)")
    index = getattr(loader.dataset, "index", None)
    if index is None:
        raise ValueError("The inference dataset exposes no index, so coverage cannot be checked.")
    dropped = sorted(map(str, input_index.served - _served(index, infer_cfg.data.staging)))
    if dropped:
        raise ValueError(f"The loader serves none of these inputs: {dropped}.")

    chains = AdapterChainBuilder(config.adapters).build()
    if owns_normalization and chains.get("pre_model"):
        raise ValueError(
            "This strategy inverts the k-space normalization on its own output, so the "
            f"pre_model chain {[type(s).__name__ for s in chains['pre_model']]} cannot be "
            "placed in front of it at inference. Remove adapters.pre_model from this arm or "
            "serve it through validation."
        )
    finish = finalize or (lambda tensor: tensor)
    writer = OutputWriter(mode.output, out_dir)
    assembler = VolumeAssembler(writer)
    affines: dict[str, np.ndarray | None] = {}
    sources: dict[str, DicomSource | None] = {}
    dataset = str(getattr(config.data.dataset_type, "value", config.data.dataset_type))
    slices = 0
    patch = config.data.sampling.patch_size
    chunk = chunk_size_of(config)
    feeds: set[str] = set()
    device = torch.device(device)
    # The loader is the validation loader, so its knob carries over to inference.
    val_cfg = getattr(infer_cfg, "validation", None)
    prefetch = resolve_feed_depth(
        val_cfg.loader if val_cfg is not None else None, device, "validation.loader.device_prefetch"
    )
    feed = open_feed(
        loader,
        device,
        prefetch,
        knob="validation.loader.device_prefetch",
        owner=loader,
        volumes_ahead=False,
    )
    try:
        with torch.no_grad():
            for batch in feed:
                if sampling == "retrospective" and "target" not in batch:
                    raise ValueError(
                        "input_sampling='retrospective' but the batch carries no target."
                    )
                volume = single(batch["dicom_volume"]) if "dicom_volume" in batch else None
                source: Input = (Path(single(batch["source_path"])).resolve(), volume)
                fid = scans.name(source, volume_id(batch, gated=gate is not None, dataset=dataset))
                if source in scans.names:  # what a strategy or the adapter bank calls the volume
                    batch = {**batch, "file_id": [fid], "volume_name": [fid], "numbered": [fid]}
                if fid not in affines:
                    refuse_other_grid(scans, source, batch["input"].shape[2:4], mode.output.format)  # ty: ignore[missing-union-attribute]
                    affines[fid] = scans.affine(source)
                    sources[fid] = scans.dicom.get(source)
                volume_item, volume_planes, volume_feed_kind = model_feed(batch, patch)
                feeds.add(volume_feed_kind.value)
                planes_out: list[int] = []
                rows_out: list[torch.Tensor] = []
                for item, planes in row_chunks(volume_item, volume_planes, volume_feed_kind, chunk):
                    x = item["input"]
                    scale = batch_scale(item, spec)
                    model_input = x if owns_normalization else apply_pre_model(chains, x)
                    output = predict(model_input, item)
                    if gate is not None:
                        gate.observe_batch(fid, output, item, scale if owns_normalization else None)
                    if scale is not None and not owns_normalization:
                        output = spec.denormalize(output, scale, channel_dim=1)
                    output = apply_post_model(
                        chains, output, PostModelContext(input_shape=tuple(x.shape))
                    )
                    (rows,), _ = fold_depth_into_batch(output)
                    planes_out.extend(planes)
                    rows_out.append(finish(rows).detach())
                # One device-to-host copy per batch instead of one per chunk.
                host_rows = (rows_out[0] if len(rows_out) == 1 else torch.cat(rows_out)).cpu()
                for plane_index, row in zip(planes_out, host_rows, strict=True):
                    assembler.add(fid, plane_index, row)
                slices += len(planes_out)
    finally:
        feed.close()
        discard()

    if gate is not None:
        gate.decide_all()
        gate.write_decisions(out_dir)
        for fid in gate.abstained():
            assembler.discard(fid)

    written = assembler.write_all(affines, sources, turned=scans.turned)
    if evaluator is not None:
        for fid in assembler.file_ids:
            evaluator.observe(case_id=fid, prediction=torch.from_numpy(assembler.written(fid)))
    volumes = {fid: assembler.written(fid) for fid in written} if measured else {}
    measures = write_label_measures(
        config, volumes, written, affines, device, writer.extension
    )
    logger.info("[INFER-DIRECTORY] %d slices -> %d volumes", slices, len(written))
    return {
        "outputs": [str(p) for paths in written.values() for p in paths],
        "input_sampling": sampling,
        "output_format": mode.output.format,
        "imported_inputs": scans.stamp(),
        "canonical_orientation": scans.turned,
        "dicom_series": writer.dicom_reports,
        "label_measures": [str(p) for p in measures],
        "loader_mask": "chain" if sampling == "retrospective" else "file",
        "normalization_owner": normalization_owner(spec.enabled, owns_normalization),
        "kspace_denormalized": spec.enabled and not owns_normalization,
        "pre_model": [type(step).__name__ for step in chains.get("pre_model", [])],
        "num_slices": slices,
        "volume_feed": sorted(feeds),
        "chunk_size": chunk,
        "device_prefetch": prefetch,
        "num_volumes": len(written),
        "index_path": str(out_dir / INDEX_NAME),
        "data_plane": director.split_provenance.plane,
        "ood_gate": ABSENT if gate is None else gate.provenance(),
    }


__all__ = [
    "INDEX_NAME",
    "PredictFn",
    "normalization_owner",
    "run_infer_through_director",
]
