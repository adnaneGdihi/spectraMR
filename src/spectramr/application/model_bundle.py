"""A model bundle: a versioned folder with a checkpoint's weights, config, card and checksums.

Loading runs no code from the folder: the weights are safetensors, the config is JSON, and a
config that names code outside ``spectramr`` is refused. Packing strips the training machine's
absolute paths and host and user names (:mod:`~spectramr.application.bundle_scrub`).
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any, cast

from pydantic import BaseModel, ConfigDict, Field

from spectramr import __version__
from spectramr.application.bundle_scrub import scrub
from spectramr.application.release_model_card import model_card_from_manifest
from spectramr.infrastructure.checkpointing import codecs
from spectramr.infrastructure.checkpointing.manifest import UNKNOWN_MARKERS, require_manifest
from spectramr.infrastructure.checkpointing.migration.commit import sha256_of
from spectramr.infrastructure.checkpointing.payload import RunState
from spectramr.infrastructure.validation.resolved_config_artifact import (
    DATA_ROOT_KEY,
    DECLARED_KEY,
)
from spectramr.infrastructure.validation.resolved_config_rebuild import regrade_declared
from spectramr.models.model_cards import ModelLimitations, UsageGuidelines

BUNDLE_SCHEMA = 1
MANIFEST_NAME = "bundle.json"
WEIGHTS_NAME = "weights.safetensors"
CONFIG_NAME = "resolved_config.json"
CARD_NAME = "model_card.json"
FILES: tuple[str, ...] = (WEIGHTS_NAME, CONFIG_NAME, CARD_NAME)
#: Parts inference reads; optimizer, scheduler, RNG and strategy state stay behind.
_PARTS: tuple[str, ...] = ("meta", "models", "ema", "ops")
_CODE_KEYS = frozenset({"strategy_class", "target", "_target_", "class_path", "module_path"})
_DOTTED = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+")

Text = Annotated[str, Field(min_length=1)]
Slug = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class InputRequirements(_Strict):
    """What the input must be. Recorded for the user; inference does not check it."""

    contrast: list[Text] = Field(min_length=1)
    field_strength_tesla: list[Annotated[float, Field(gt=0)]] = Field(min_length=1)
    matrix: list[Annotated[int, Field(gt=0)]] = Field(min_length=2, max_length=3)
    coils: int = Field(ge=1)


class BundleCard(_Strict):
    """What only the author knows. Every field is required except the two provenance ones."""

    name: Slug
    version: Slug
    inputs: InputRequirements
    training_data: Text
    metrics: dict[Text, Annotated[float, Field(allow_inf_nan=False)]] = Field(min_length=1)
    intended_use: Text
    limits: Text
    licence: Text
    #: Declared only for a checkpoint that does not record them.
    code_revision: Text | None = None
    spectramr_io_version: Text | None = None


class BundleManifest(BundleCard):
    schema_version: int
    code_revision: Text
    spectramr_io_version: Text
    spectramr_version: Text
    code_dirty: bool | None
    files: dict[str, Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]]


def _recorded(field: str, recorded: str | None, declared: str | None) -> str:
    """The checkpoint's value, else the card's; a disagreement or neither raises."""
    if recorded is None or recorded in UNKNOWN_MARKERS:
        if declared is None:
            raise ValueError(f"the checkpoint records no {field}; declare it in the card")
        return declared
    if declared is not None and declared != recorded:
        raise ValueError(f"the card declares {field}={declared!r}; the checkpoint has {recorded!r}")
    return recorded


def check_config(declared: Mapping[str, Any]) -> None:
    """Refuse a declared config that would import code the framework does not ship."""
    plugins = declared.get("plugins") or {}
    if plugins.get("enabled") or plugins.get("paths"):
        raise ValueError("a bundle config may not declare plugins: loading would import them")
    stack: list[tuple[str, Any]] = [("", declared)]
    while stack:
        key, value = stack.pop()
        if isinstance(value, Mapping):
            stack.extend((str(k), v) for k, v in value.items())
        elif isinstance(value, list):
            stack.extend((key, v) for v in value)
        elif (
            key in _CODE_KEYS
            and isinstance(value, str)
            and _DOTTED.fullmatch(value)
            and not value.startswith("spectramr.")
        ):
            raise ValueError(f"a bundle config may not import {value!r} (key {key!r})")


def pack_bundle(checkpoint: Path, card: Mapping[str, Any], out: Path) -> Path:
    """Write ``out/<name>-<version>/`` from a checkpoint and its run's resolved config.

    Raises on a missing card field, a checkpoint without a manifest or resolved config,
    and a folder that already exists. The source run is only read.
    """
    spec = BundleCard.model_validate(scrub(card))
    declared, config = regrade_declared(checkpoint)
    check_config(declared)
    state = codecs.read(checkpoint)
    meta = scrub(state["meta"])
    ops = scrub(state.get("ops"))
    manifest = require_manifest(meta, context="infer")
    run = manifest.get("run", {})
    versions = run.get("library_versions", {})
    target = out / f"{spec.name}-{spec.version}"
    if target.exists():
        raise FileExistsError(f"{target} exists; a released version is never overwritten")

    model_card = model_card_from_manifest(manifest, ops)
    model_card.metadata.model_name = spec.name
    model_card.metadata.version = spec.version
    model_card.metadata.license = spec.licence
    model_card.set_limitations(ModelLimitations(performance_degradation=spec.limits))
    model_card.set_usage_guidelines(
        UsageGuidelines(
            recommended_use_cases=[spec.intended_use],
            input_format=json.dumps(spec.inputs.model_dump(), sort_keys=True),
            output_format="as written by the inference mode of the bundled config",
        )
    )
    model_card.add_additional_info("training_data", spec.training_data)
    model_card.add_additional_info("metrics", spec.metrics)

    out.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".bundle-", dir=out))
    try:
        weights = {k: v for k, v in state.items() if k in _PARTS}
        weights["meta"] = {**meta, "format": "safetensors"}
        if ops is not None:
            weights["ops"] = ops
        codecs.write(staging / WEIGHTS_NAME, cast(RunState, weights))
        payload = json.loads(config.read_text())
        # Provenance only, and the rebuild refuses it once the root it names is rewritten.
        payload.pop(DATA_ROOT_KEY, None)
        # A node-local copy for training; its root must be absolute, so it cannot be rewritten.
        payload[DECLARED_KEY].get("data", {}).pop("staging", None)
        (staging / CONFIG_NAME).write_text(json.dumps(scrub(payload), indent=2) + "\n")
        model_card.save_json(staging / CARD_NAME)
        body = BundleManifest(
            **spec.model_dump(exclude={"code_revision", "spectramr_io_version"}),
            schema_version=BUNDLE_SCHEMA,
            code_revision=_recorded("code_revision", run.get("git_sha"), spec.code_revision),
            code_dirty=run["git_dirty"] if isinstance(run.get("git_dirty"), bool) else None,
            spectramr_version=versions.get("spectramr") or __version__,
            spectramr_io_version=_recorded(
                "spectramr_io_version", versions.get("spectramr_io"), spec.spectramr_io_version
            ),
            files={name: sha256_of(staging / name) for name in FILES},
        )
        (staging / MANIFEST_NAME).write_text(body.model_dump_json(indent=2) + "\n")
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return target


def verify_bundle(folder: Path) -> BundleManifest:
    """Return the manifest of an intact bundle; raise on anything missing, added or changed."""
    path = folder / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"{folder} has no {MANIFEST_NAME}")
    manifest = BundleManifest.model_validate_json(path.read_text())
    if manifest.schema_version != BUNDLE_SCHEMA:
        raise ValueError(f"bundle schema {manifest.schema_version} is not {BUNDLE_SCHEMA}")
    if set(manifest.files) != set(FILES):
        raise ValueError(f"{path} must list exactly {sorted(FILES)}, not {sorted(manifest.files)}")
    present = {entry.name for entry in folder.iterdir()}
    expected = {*FILES, MANIFEST_NAME}
    if present != expected:
        raise ValueError(
            f"{folder}: missing {sorted(expected - present)}, unexpected {sorted(present - expected)}"
        )
    for name, digest in manifest.files.items():
        file = folder / name
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"{file} is not a regular file")
        if sha256_of(file) != digest:
            raise ValueError(f"{file}: checksum does not match {MANIFEST_NAME}")
    check_config(regrade_declared(folder / WEIGHTS_NAME)[0])
    return manifest


__all__ = ["BundleCard", "BundleManifest", "check_config", "pack_bundle", "verify_bundle"]
