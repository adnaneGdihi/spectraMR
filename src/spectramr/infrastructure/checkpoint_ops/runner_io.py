"""File and construction work of the operation runner: sources in, model and loaders built, output out."""

import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from spectramr.config.schemas.enums import SplitRole
from spectramr.core.module_utils import strip_wrapper_prefixes
from spectramr.core.seeding import SeedPlan, active_plan, install_plan
from spectramr.data.index.path_resolver import PathResolver
from spectramr.data.plane.device_host import host_batches
from spectramr.infrastructure.builders.directors.test_split import (
    CALIBRATION_SPLIT_ROLE,
    TEST_BATCH_SIZE,
    config_for_test_split,
    verified_calibration_split,
)
from spectramr.infrastructure.checkpoint_ops.data_overrides import apply_source_overrides
from spectramr.infrastructure.checkpoint_ops.registry import CheckpointOpEntry
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.layout import CHECKPOINT_SUBDIR, run_dir_of
from spectramr.infrastructure.checkpointing.manifest import require_manifest
from spectramr.infrastructure.checkpointing.migration.commit import sha256_of
from spectramr.infrastructure.checkpointing.payload import RunState, build_meta
from spectramr.infrastructure.checkpointing.ref import resolve
from spectramr.infrastructure.checkpointing.restore import part_state
from spectramr.infrastructure.validation.resolved_config_artifact import resolved_config_beside

REPORT_NAME = "operation_report.json"


def read_sources(refs: Sequence[Path]) -> tuple[list[Path], list[RunState]]:
    """Each source once through the codec; a file with no usable manifest is refused."""
    paths = [resolve(ref) for ref in refs]
    states = [codecs.read(path) for path in paths]
    for state in states:
        require_manifest(state["meta"], context="infer")
    return paths, states


@dataclass(frozen=True)
class LoaderSpec:
    """One declarable loader: the settings it reads, the split it serves, the manifest it records."""

    settings: Callable[[Any], Any]  # frozen run settings -> the settings the director builds from
    role: SplitRole
    half: int  # index into ``build_dataloaders``' ``(train, val)``
    manifest_key: str  # the ``data.source`` field naming the manifest file an operation stamps by hash
    kwargs: tuple[tuple[str, Any], ...] = ()


def _run_settings(settings: Any) -> Any:
    return settings


#: The one loader table; ``train`` and ``val`` come from one build; ``calibration`` and ``test`` each
#: build their own and serve one slice per batch (the batch size is forced to 1, not configurable).
LOADERS: dict[str, LoaderSpec] = {
    "train": LoaderSpec(_run_settings, SplitRole.TRAINING, 0, "index_path"),
    "val": LoaderSpec(_run_settings, SplitRole.EVALUATION, 1, "validation_index_path"),
    "calibration": LoaderSpec(
        verified_calibration_split,
        CALIBRATION_SPLIT_ROLE,
        1,
        "calibration_index_path",
        (("val_batch_size", 1),),
    ),
    "test": LoaderSpec(
        config_for_test_split,
        SplitRole.EVALUATION,
        1,
        "test_index_path",
        (("val_batch_size", TEST_BATCH_SIZE),),
    ),
}


def build_loaders(
    names: Sequence[str], settings: Any, operation: str, device: str | None = None
) -> dict[str, Any]:
    """The named loaders; those sharing settings and kwargs share one director build (TRAINING if any is).

    Their transforms run on ``device`` and the batches come back to the host, which an operation may
    keep whole cohorts of.
    """
    unknown = [n for n in names if n not in LOADERS]
    if unknown:
        raise ValueError(f"operation {operation!r} asks for loader(s) {unknown}; known: {sorted(LOADERS)}")
    groups: dict[tuple, list[str]] = {}
    for name in names:
        spec = LOADERS[name]
        groups.setdefault((spec.settings, spec.kwargs), []).append(name)
    from spectramr.infrastructure.builders.directors.data_pipeline_director import (
        DataPipelineDirector,
    )

    if device is not None and active_plan() is None:  # the device chain keys its draws by the run's plan
        install_plan(SeedPlan.from_settings(settings))
    loaders: dict[str, Any] = {}
    for (make, kwargs), members in groups.items():
        training = any(LOADERS[n].role is SplitRole.TRAINING for n in members)
        built = DataPipelineDirector(make(settings), device).build_dataloaders(
            num_workers=0,
            persistent_workers=False,
            split_role=SplitRole.TRAINING if training else LOADERS[members[0]].role,
            val_only=not any(LOADERS[n].half == 0 for n in members),
            **dict(kwargs),
        )
        loaders.update({n: host_batches(built[LOADERS[n].half]) for n in members})
    return loaders


def chain_stamps(loaders: Mapping[str, Any]) -> dict[str, Any]:
    """Where each loader's transforms ran, by name; a loader that recorded none is left out."""
    stamps = {name: getattr(loader, "chain_stamp", None) for name, loader in loaders.items()}
    return {name: stamp for name, stamp in stamps.items() if stamp is not None}


def manifest_sha256(name: str, settings: Any) -> str:
    """The hash of the manifest file loader ``name`` reads; an undeclared manifest raises."""
    key = LOADERS[name].manifest_key
    path = getattr(settings.data.source, key, None)
    if not isinstance(path, str) or not path:
        raise ValueError(f"loader {name!r} needs data.source.{key}")
    return sha256_of(Path(PathResolver.resolve(path, must_exist=True)))


def load_settings(entry: CheckpointOpEntry, anchor: Path, overrides: Mapping[str, str] | None = None) -> Any:
    """The run's frozen settings, with the YAML's manifest overrides applied, when the operation needs them, else ``None``."""
    unknown = [n for n in entry.loaders if n not in LOADERS]
    if unknown:
        raise ValueError(f"operation {entry.name!r} asks for loader(s) {unknown}; known: {sorted(LOADERS)}")
    if not entry.needs_model and not entry.loaders:
        return None
    artifact = resolved_config_beside(anchor)
    if artifact is None:
        raise FileNotFoundError(
            f"operation {entry.name!r} needs the run's settings; no resolved_config.json beside {anchor}"
        )
    from spectramr.infrastructure.validation.resolved_config_rebuild import (
        settings_from_resolved_config,
    )

    return apply_source_overrides(settings_from_resolved_config(artifact), overrides or {})


def build_model_and_loaders(
    entry: CheckpointOpEntry, settings: Any, device: str
) -> tuple[nn.Module | None, dict[str, Any]]:
    """The one model and the declared loaders, built from the run's frozen settings."""
    if settings is None:
        return None, {}
    model = None
    if entry.needs_model:
        from spectramr.infrastructure.training.builders.model_builder import ModelBuilder

        model = (
            ModelBuilder(settings, torch.device(device))
            .build_generator()
            .validate()
            .build()["generator"]
        )
    return model, build_loaders(entry.loaders, settings, entry.name, device)


def scoring_forward(settings: Any, model: nn.Module, device: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """The source arm's ``BaseInferenceStrategy.forward_tensor``, bound to the one ``model``.

    The strategy resolves from the run's settings through the same two owners ``infer`` uses, so an
    operation scores what the arm serves. Built once per run; an unresolvable family raises.
    """
    from spectramr.infrastructure.checkpoint_ops.scoring_refusals import refuse_unscorable
    from spectramr.infrastructure.inference.inference_factory import (
        InferenceStrategyFactory,
        resolve_inference_family,
    )
    from spectramr.infrastructure.training.utils.domain_inference import infer_output_domain

    strategy = InferenceStrategyFactory.create(
        model,
        torch.device(device),
        settings.model_dump(),
        strategy_type=refuse_unscorable(settings, resolve_inference_family(settings)),
        output_domain=infer_output_domain(settings),
    )
    return strategy.forward_tensor


def lazy_scoring_forward(settings: Any, model: nn.Module, device: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """``scoring_forward`` resolved on first call, so a needs_model operation that never scores builds no strategy."""
    cell: list[Callable[[torch.Tensor], torch.Tensor]] = []

    def forward(x: torch.Tensor) -> torch.Tensor:
        if not cell:
            cell.append(scoring_forward(settings, model, device))
        return cell[0](x)

    return forward


def weight_loader(
    model: nn.Module | None, states: Sequence[RunState], paths: Sequence[Path]
) -> Callable[[int, str], None]:
    """``load_weights(i, part)``: swap one source's part into the one model, strictly, without re-reading."""

    def load_weights(index: int, part: str) -> None:
        if model is None:
            raise RuntimeError(
                "this operation declared needs_model=False; there is no model to load into"
            )
        loaded = strip_wrapper_prefixes(part_state(states[index], part, source=paths[index]))
        model.load_state_dict(loaded, strict=True)

    return load_weights


def output_in_run_dir(run_dir: Path, first_source: Path) -> Path:
    """The output of an operation a campaign placed in its own arm directory (where ``checkpoint_from`` looks)."""
    return run_dir / CHECKPOINT_SUBDIR / first_source.name


def default_output(first_source: Path, operation: str) -> Path:
    run_dir = run_dir_of(first_source)
    if run_dir is None:
        raise ValueError(
            f"{first_source} is not <run>/checkpoints/<name>; name the output file with `output:`"
        )
    return run_dir / "operations" / operation / CHECKPOINT_SUBDIR / first_source.name


def stamp_output(
    entry: CheckpointOpEntry,
    produced: RunState,
    states: Sequence[RunState],
    paths: Sequence[Path],
    out: Path,
    digests: Sequence[str] | None = None,
) -> RunState:
    """The produced state with the runner's manifest record: stage, operation, parents, history."""
    meta, manifest = produced["meta"], produced["meta"]["manifest"]
    digests = [sha256_of(p) for p in paths] if digests is None else digests
    parents = [
        {
            "run_id": s["meta"]["manifest"]["run"]["run_id"],
            "config_fingerprint": s["meta"]["manifest"]["run"]["config_fingerprint"],
            "file_sha256": digest,
        }
        for s, digest in zip(states, digests, strict=True)
    ]
    lifecycle = {
        **manifest.get("lifecycle", {}),
        "stage": entry.stage.value,
        "operation": entry.name,
        "parents": parents,
        "history": [*manifest.get("lifecycle", {}).get("history", []), entry.name],
    }
    stamped = build_meta(
        role=meta["role"],
        reason=meta["reason"],
        epoch=meta["epoch"],
        step=meta["step"],
        fmt=out.suffix.removeprefix("."),
        topology=meta["topology"],
        manifest={**manifest, "lifecycle": lifecycle},
        best_metric=meta["best_metric"],
        transform_signature=meta.get("transform_signature"),
        data_position=meta.get("data_position"),
    )
    if "conversion" in meta:
        stamped["conversion"] = meta["conversion"]
    return {**produced, "meta": stamped}


def output_dir(out: Path) -> Path:
    """The directory holding the report and the frozen settings: the output's run directory."""
    return out.parent.parent if out.parent.name == CHECKPOINT_SUBDIR else out.parent


def publish_settings(anchor: Path, out: Path) -> None:
    """Put the run's frozen settings beside the output so ``predict`` can rebuild from it."""
    artifact = resolved_config_beside(anchor)
    if artifact is not None and output_dir(out) != artifact.parent:
        shutil.copy2(artifact, output_dir(out) / artifact.name)
