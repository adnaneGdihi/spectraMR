"""A tiny source, context and runner loop shared by the calibration-certificate operation tests."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from torch import nn

from spectramr.infrastructure.checkpoint_ops.types import OperationContext
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.payload import build_meta
from tests.fixtures.golden_io import GOLDEN_ROOT
from tests.fixtures.manifest_stub import stub_manifest


def source_of(model: nn.Module) -> dict:
    manifest = {**stub_manifest(), "lifecycle": {"stage": "pretrain", "parents": [], "history": []}}
    meta = build_meta(
        role="step", reason="periodic", epoch=1, step=1, fmt="pt",
        topology={"world_size": 1, "parallel_strategy": "none"}, manifest=manifest,
    )  # fmt: skip
    return {"meta": meta, "models": {"generator": model.state_dict()}}


def settings_of() -> SimpleNamespace:
    source = SimpleNamespace(calibration_index_path=__file__, test_index_path=__file__)
    return SimpleNamespace(data=SimpleNamespace(source=source))


def v1_manifest(root: Path, stem: str, subject: str) -> str:
    """A real one-volume v1 manifest under ``root``."""
    from spectramr.data.index.manifest_v1 import write_v1

    folder = root / f"{stem}_cohort"
    folder.mkdir()
    (folder / f"{stem}.h5").touch()
    rows = [{"path": f"{stem}.h5", "subject_id": subject, "contrast": "T1"}]
    return str(write_v1("manifest_from_files", folder, "brain_fastmri", rows, folder / "m.json"))


def settings_with_manifests(root: Path) -> SimpleNamespace:
    """Settings naming two real v1 manifests of different patients, which the split witness reads."""
    source = SimpleNamespace(
        calibration_index_path=v1_manifest(root, "calibration", "sub-01"),
        test_index_path=v1_manifest(root, "test", "sub-02"),
    )
    return SimpleNamespace(data=SimpleNamespace(dataset_type="kspace", source=source))


def ctx_of(
    config, trained: nn.Module, fresh: nn.Module, batches, tmp_path: Path, **extra
) -> OperationContext:
    """``fresh`` is the built model; ``load_weights`` swaps in ``trained``'s state, as the runner does."""
    sources = [source_of(trained)]
    return OperationContext(
        sources=sources,
        config=config,
        loaders={"calibration": batches},
        device="cpu",
        model=fresh,
        load_weights=lambda i, part: fresh.load_state_dict(sources[i]["models"][part]),
        settings=settings_of(),
        source_paths=[tmp_path / "best.pt"],
        **extra,
    )


def normalised(payload: Any, tmp_path: Path) -> str:
    text = json.dumps(payload, default=str, sort_keys=True).replace(str(tmp_path), "<tmp>")
    return json.dumps(json.loads(text), sort_keys=True)


def golden_text(name: str) -> str:
    return json.dumps(
        json.loads((GOLDEN_ROOT / "calibration" / f"{name}.json").read_text()), sort_keys=True
    )


def run_through_runner(
    tmp_path: Path, monkeypatch, op_name: str, block: dict, model: nn.Module, batches, sources=1
):
    """``run_operation`` on a YAML, with the settings and loaders swapped for the tiny ones."""
    from spectramr.infrastructure.checkpoint_ops import runner, runner_io

    ckpts = []
    for i in range(sources):
        path = tmp_path / f"run{i}" / "checkpoints" / "step_00000001.pt"
        path.parent.mkdir(parents=True)
        codecs.write(path, source_of(model))
        ckpts.append(path)
    settings = settings_with_manifests(tmp_path)
    monkeypatch.setattr(runner_io, "load_settings", lambda e, a, o=None: settings)
    monkeypatch.setattr(
        runner_io, "build_model_and_loaders", lambda e, s, d: (model, {"calibration": batches})
    )
    lines = "\n".join(f"  {k}: {json.dumps(v)}" for k, v in block.items())
    yaml_path = tmp_path / "op.yaml"
    yaml_path.write_text(
        f"operation: {op_name}\nsources: [{', '.join(str(c) for c in ckpts)}]\ndevice: cpu\nblock:\n{lines}\n"
    )
    result = runner.run_operation(yaml_path)
    out = ckpts[0].parent.parent / "operations" / op_name / "checkpoints" / ckpts[0].name
    return result, codecs.read(out), out


def op_config(cls, **knobs):
    """TEST ONLY: an operation config built without the production floors (the golden cohort has 4 images)."""
    return cls.model_construct(**knobs)
