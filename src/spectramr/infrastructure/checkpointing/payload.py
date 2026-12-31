"""The one envelope every checkpoint file holds, and its version gate.

Earlier files used two envelopes with different key spellings. Schema 1 replaced both and
schema 2 adds the required provenance manifest and the ``ops`` part. A file of any other
version is refused with the converter's name rather than read by a guess.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, NotRequired, TypedDict, cast

from spectramr import __version__
from spectramr.infrastructure.checkpointing.layout import run_dir_of, validate_format
from spectramr.infrastructure.checkpointing.manifest import Manifest, check_sections
from spectramr.infrastructure.checkpointing.ops_part import check_ops

SCHEMA_VERSION = 2
#: Pre-1.0 files -> schema 2, in one step.
CONVERTER = "scripts/migrations/convert_checkpoints_v1.py"
#: Schema-1 files -> schema 2.
CONVERTER_V2 = "scripts/migrations/convert_checkpoints_v2.py"

#: Top-level parts a RunState may carry; ``meta`` and ``models`` are required.
PARTS: tuple[str, ...] = (
    "meta",
    "models",
    "ema",
    "optim",
    "sched",
    "scaler",
    "rng",
    "strategy",
    "early_stopping",
    "condition_controller",
    "ops",
)
REQUIRED_PARTS: tuple[str, ...] = ("meta", "models")
META_KEYS: frozenset[str] = frozenset(
    {
        "schema_version", "role", "reason", "epoch", "step", "format", "topology",
        "best_metric", "native_tag", "spectramr_version", "transform_signature",
        "data_position", "manifest", "conversion", "seeds", "chain_device",
    }
)  # fmt: skip
ROLES: tuple[str, ...] = ("step", "best")
#: Why a file was written; a best file's reason is always ``best``.
REASONS: tuple[str, ...] = ("periodic", "final", "loss_schedule", "yield", "best")

#: Keys of the two pre-1.0 envelopes and their flattened safetensors prefixes. A file holding
#: none, under a name no pre-1.0 run used, was not written by spectramr: no converter applies.
LEGACY_ENVELOPE_KEYS = frozenset(
    {
        "global_step",
        "optimizer_g",
        "optimizer_d",
        "scaler_state",
        "ema_state",
        "strategy_state",
        "early_stopping_state",
        "rng_state",
        "model_state_dict",
        "optimizer_state_dict",
        "ema_state_dict",
    }
)
LEGACY_FLAT_PREFIXES: tuple[str, ...] = (
    "model_state_dict_",
    "ema_state_dict_",
    "_pickle_",
    "_meta_",
    "optimizer_state_dict__",
    "extra_optimizer_states__",
)
#: A pre-1.0 run named every file ``checkpoint_*``; DeepSpeed's consolidated best was a
#: bare state dict, so for it the name is the only signal.
LEGACY_NAME_PREFIX = "checkpoint_"
DOCS = "docs/checkpointing.rst"


class SchemaVersionError(ValueError):
    """A checkpoint written before schema 1, or by a newer build."""


class NotARunStateError(SchemaVersionError):
    """A weights file no spectramr run wrote: a bare state dict or another tool's file."""


def _has_envelope_keys(keys: Iterable[object]) -> bool:
    names = [k for k in keys if isinstance(k, str)]
    return any(k in LEGACY_ENVELOPE_KEYS or k.startswith(LEGACY_FLAT_PREFIXES) for k in names)


def _names_of(source: str) -> tuple[str, ...]:
    """The file's own name and, for a symlink, the name it finally resolves to."""
    path = Path(source)
    return (path.name, path.resolve().name) if path.is_symlink() else (path.name,)


def refuse_without_meta(source: str, keys: Iterable[object]) -> SchemaVersionError | None:
    """The refusal for a file without ``meta``, or ``None`` when it is a pre-1.0 envelope.

    Envelope keys mean a pre-1.0 spectramr file, which the caller sends to the converter.
    A ``checkpoint_*`` name alone may be DeepSpeed's bare consolidated best or another
    tool's weights, so that refusal names both remedies. Anything else is foreign.
    """
    keys = list(keys)
    if _has_envelope_keys(keys):
        return None
    shown = sorted(str(k) for k in keys)[:5]
    scope = (
        "model.checkpoint_path, a stage's checkpoint_path, the stage-1 VAE and the "
        "diffusion and teacher priors read only checkpoints a spectramr run wrote; "
        f"external weights are out of scope (see {DOCS})."
    )
    # A pre-1.0 run published its best as a ``best.*`` symlink to a legacy-named file, so
    # the target's name decides, not the alias a child arm was handed.
    if any(n.startswith(LEGACY_NAME_PREFIX) for n in _names_of(source)):
        return SchemaVersionError(
            f"{source} has no 'meta' part (first keys {shown}). If a pre-1.0 spectramr run "
            f"wrote it, convert the run first: python {CONVERTER} <run_dir>. Otherwise: "
            f"{scope}"
        )
    return NotARunStateError(
        f"{source} is not a spectramr RunState (no 'meta' part; first keys {shown}). {scope}"
    )


class Topology(TypedDict):
    world_size: int
    parallel_strategy: str


class BestMetric(TypedDict):
    name: str
    value: float


class Meta(TypedDict):
    schema_version: int
    role: str
    reason: str
    epoch: int
    step: int
    format: str
    topology: Topology
    best_metric: BestMetric | None
    native_tag: str | None
    spectramr_version: str
    #: The val-chain signature at training time (``compute_infer_signature``); None before X6.
    transform_signature: str | None
    #: Where the train loader stood: ``epoch``, ``batch_offset`` into it, ``batches_per_epoch``.
    #: Absent from older files, whose position a resume derives from ``step``.
    data_position: NotRequired[dict[str, int] | None]
    #: The seed handler's record (``SeedPlan.provenance``); absent from files written before it.
    seeds: NotRequired[dict[str, Any]]
    #: The run's provenance record; the owner of the config fingerprint and the git sha.
    manifest: Manifest
    #: What the pre-1.0 converter did to the file; absent from files a run wrote.
    conversion: NotRequired[dict[str, Any]]


class RunState(TypedDict, total=False):
    meta: Meta
    models: dict[str, dict[str, Any]]
    ema: dict[str, Any]
    optim: dict[str, Any]
    sched: dict[str, Any]
    scaler: dict[str, Any]
    rng: dict[str, Any]
    strategy: dict[str, Any]
    early_stopping: dict[str, Any]
    condition_controller: dict[str, Any]
    #: Tensors an operation or strategy produced, keyed by producer name (``manifest.lifecycle.history``).
    ops: dict[str, Any]


def _non_negative(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"checkpoint meta.{name} must be a non-negative int, got {value!r}")
    return value


def build_meta(
    *,
    role: str,
    reason: str,
    epoch: int,
    step: int,
    fmt: str,
    topology: Topology,
    manifest: Manifest,
    best_metric: BestMetric | None = None,
    native_tag: str | None = None,
    transform_signature: str | None = None,
    data_position: dict[str, int] | None = None,
    seeds: dict[str, Any] | None = None,
    chain_device: str = "cpu",
) -> Meta:
    """Build the ``meta`` part, refusing a combination the reader could misread."""
    if role not in ROLES:
        raise ValueError(f"checkpoint role {role!r} is not one of {list(ROLES)}")
    if reason not in REASONS:
        raise ValueError(f"checkpoint reason {reason!r} is not one of {list(REASONS)}")
    if (role == "best") != (reason == "best"):
        raise ValueError(f"a {role!r} checkpoint cannot have reason {reason!r}")
    if (role == "best") != (best_metric is not None):
        raise ValueError("best_metric is required on a best checkpoint and only there")
    meta = Meta(
        schema_version=SCHEMA_VERSION,
        role=role,
        reason=reason,
        epoch=_non_negative("epoch", epoch),
        step=_non_negative("step", step),
        format=validate_format(fmt),
        topology=topology,
        best_metric=best_metric,
        native_tag=native_tag,
        spectramr_version=__version__,
        transform_signature=transform_signature,
        manifest=manifest,
    )
    if seeds is not None:
        meta["seeds"] = seeds
    if chain_device != "cpu":  # an absent key means the CPU, as in every earlier file
        meta["chain_device"] = chain_device
    if data_position is not None:
        meta["data_position"] = {
            k: _non_negative(f"data_position.{k}", v) for k, v in data_position.items()
        }
    check_sections(manifest, source="build_meta")
    return meta


def validate(state: Any, *, source: str) -> RunState:
    """Return ``state`` typed as a RunState, or raise naming what is wrong.

    Raises:
        TypeError: ``state`` is not a mapping.
        SchemaVersionError: ``meta.schema_version`` is absent or not ``SCHEMA_VERSION``
            (a schema-1 file names the converter and the run directory).
        ValueError: An unknown part or meta key, a missing manifest, an ``ops`` key the
            manifest does not declare, or ``models`` missing or not a mapping of mappings.
    """
    if not isinstance(state, Mapping):
        raise TypeError(f"checkpoint {source} holds {type(state).__name__}, not a mapping")
    meta = state.get("meta")
    if meta is None and (refusal := refuse_without_meta(source, state)) is not None:
        raise refusal
    version = meta.get("schema_version") if isinstance(meta, Mapping) else None
    if version == 1:
        raise SchemaVersionError(
            f"checkpoint {source} is schema 1 and this build reads {SCHEMA_VERSION}. Convert "
            f"the run once: python {CONVERTER_V2} {(run_dir_of(source) or Path(source).parent)}  (add --dry-run to "
            "preview; --archive-originals keeps the schema-1 files)"
        )
    if version != SCHEMA_VERSION:
        raise SchemaVersionError(
            f"checkpoint {source} has schema_version {version!r}; this build reads "
            f"{SCHEMA_VERSION}. Convert the run first: python {CONVERTER} {(run_dir_of(source) or Path(source).parent)}"
        )
    unknown = sorted(set(state) - set(PARTS))
    if unknown:
        raise ValueError(f"checkpoint {source} has unknown part(s) {unknown}")
    foreign = sorted(set(meta) - META_KEYS)
    if foreign:
        raise ValueError(f"checkpoint {source} has unknown meta key(s) {foreign}")
    if "manifest" not in meta:
        raise ValueError(f"checkpoint {source} has no meta['manifest']; schema 2 requires it")
    check_sections(meta["manifest"], source=f"checkpoint {source}")
    models = state.get("models")
    if not isinstance(models, Mapping) or not all(isinstance(v, Mapping) for v in models.values()):
        raise ValueError(f"checkpoint {source} needs 'models' as a mapping of state dicts")
    if "ops" in state:
        check_ops(state["ops"], meta["manifest"], source)
    return cast(RunState, state)


__all__ = [
    "CONVERTER",
    "CONVERTER_V2",
    "DOCS",
    "LEGACY_ENVELOPE_KEYS",
    "META_KEYS",
    "PARTS",
    "REASONS",
    "REQUIRED_PARTS",
    "ROLES",
    "SCHEMA_VERSION",
    "BestMetric",
    "Meta",
    "NotARunStateError",
    "RunState",
    "SchemaVersionError",
    "Topology",
    "build_meta",
    "refuse_without_meta",
    "validate",
]
