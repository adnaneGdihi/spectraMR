"""The provenance record ``meta["manifest"]``: closed sections, built once per run.

SPEC-LIFECYCLE-001 I3: a REQUIRED key of the schema-2 meta; a file without it is refused, and a
schema-1 file is converted first (``manifest_converter``). No ``from __future__ import
annotations`` here: on 3.12 it breaks ``NotRequired``.
"""

from collections.abc import Mapping
from typing import Any, Literal, NotRequired, TypedDict, cast

import torch


class RunSection(TypedDict):
    config_fingerprint: str  # never None: the fail-open resolver is refused at build
    git_sha: str
    git_dirty: bool | Literal["defaulted"]  # a marker only on a converted file
    seed: int | Literal["defaulted"]
    run_id: str
    library_versions: dict[str, str]  # spectramr, torch, python, cuda_compiled
    peak_memory_gb: NotRequired[float]  # absent on CPU or before epoch 0 ends


class DataSection(TypedDict):
    split_hashes: dict[str, str]  # role -> sha256 of sorted identities
    split_identity: Literal[
        "subject_field", "subject_label", "m4raw_name", "file", "synthetic", "declared-none"
    ]
    prior_hash: str  # theta_prior_sha256, or "declared-none" when no prior is declared
    normalization: dict[str, Any]  # asdict(KSpaceNormalizationSpec)
    complex_convention: Literal[
        "complex64", "real_imag_channels", "magnitude", "unannotated", "defaulted"
    ]


class ParentRef(TypedDict):
    run_id: str
    config_fingerprint: str
    file_sha256: str


class LifecycleSection(TypedDict):
    stage: str  # a LifecycleStage value
    parents: list[ParentRef]  # [] for a root training run
    history: list[str]  # operations applied along the chain
    operation: NotRequired[str]  # present iff the operation runner wrote the file
    frozen: NotRequired[dict[str, str]]  # "<model_key>/<param>" -> checksum
    unfreeze: NotRequired[list[str]]  # inherited physics names this run changed under the override
    trainable: NotRequired[dict[str, int]]
    released_part: NotRequired[str]
    shadow_dtype: NotRequired[str]  # dtype of the EMA shadow an operation read
    adapter_key: NotRequired[str]


class GroupStat(TypedDict):
    n: int
    pooled: bool


class CalibrationSection(TypedDict):
    alpha: float
    n: int
    score: str
    aggregation: str
    tie_rule: str
    groups: dict[str, GroupStat]  # {} for a marginal gate
    grouping: NotRequired[dict[str, Any] | None]  # the declared OODGroupingConfig, None = marginal
    unseen_group: str
    table_sha256: str
    weights_sha256: str
    input_sampling: str
    transform_signature: str


class CertificatesSection(TypedDict, total=False):
    """One entry per certificate-producing operation, keyed by the operation's name."""

    phys_residual_conformal: dict[str, Any]
    equivariance_conformal: dict[str, Any]
    r1_conformal: dict[str, Any]


class ExportSection(TypedDict):
    precision: str
    quant_spec_hash: str
    quant_method: NotRequired[str]  # a CompressionQuantization value; set by compress_ptq
    pinned_scopes: NotRequired[list[str]]
    pinned_dtype: NotRequired[str]
    normalization_hash: NotRequired[str]
    calibration_manifest_sha: NotRequired[str]


class ConvertedSection(TypedDict):
    """Present iff the converter wrote the manifest: what it recovered and what it could not."""

    from_schema: int
    tool: str
    recovered: dict[str, str]  # field -> where the value came from
    defaulted: list[str]  # fields stamped with the DEFAULTED marker


class Manifest(TypedDict):
    run: RunSection
    data: DataSection
    converted: NotRequired[ConvertedSection]
    lifecycle: NotRequired[LifecycleSection]
    calibration: NotRequired[CalibrationSection]
    certificates: NotRequired[CertificatesSection]
    export: NotRequired[ExportSection]


#: Closed, like ``payload.PARTS``: a section outside it is refused, never ignored.
MANIFEST_SECTIONS: tuple[str, ...] = (
    "run",
    "data",
    "lifecycle",
    "calibration",
    "certificates",
    "export",
    "converted",
)
REQUIRED_SECTIONS: tuple[str, ...] = ("run", "data")

ManifestContext = Literal["handoff", "resume", "infer"]
CONTEXTS: tuple[str, ...] = ("handoff", "resume", "infer")

#: Explicit markers: a field that is not known is stamped with one, never left out or None.
DECLARED_NONE = "declared-none"  # the owner of this fact does not exist yet (true, not a gap)
DEFAULTED = "defaulted"  # recovered by the converter without a source
UNAVAILABLE = "unavailable"  # the probe found nothing (no git checkout)
UNRESOLVED = "unresolved"  # the resolver for this fact is not implemented yet
#: ``handoff`` refuses a manifest that carries any of these as a value.
UNKNOWN_MARKERS: frozenset[str] = frozenset({DEFAULTED, UNAVAILABLE, UNRESOLVED})

_SECTION_TYPES: dict[str, type] = {
    "run": RunSection,
    "data": DataSection,
    "lifecycle": LifecycleSection,
    "calibration": CalibrationSection,
    "certificates": CertificatesSection,
    "export": ExportSection,
    "converted": ConvertedSection,
}


def check_sections(manifest: Any, *, source: str) -> None:
    """Refuse a manifest that is not a mapping or names a section outside the closed set."""
    if not isinstance(manifest, Mapping):
        raise ValueError(f"{source}: manifest is {type(manifest).__name__}, not a mapping")
    unknown = sorted(set(manifest) - set(MANIFEST_SECTIONS))
    if unknown:
        raise ValueError(
            f"{source}: manifest has unknown section(s) {unknown}; allowed {list(MANIFEST_SECTIONS)}"
        )


def _walk(value: Any, path: str, *, refuse_unknown: bool) -> None:
    if isinstance(value, torch.Tensor):
        raise ValueError(f"{path} holds a tensor; the manifest carries scalars and hashes only")
    if isinstance(value, Mapping):
        for key, item in value.items():
            _walk(item, f"{path}.{key}", refuse_unknown=refuse_unknown)
    elif isinstance(value, list | tuple):
        for i, item in enumerate(value):
            _walk(item, f"{path}[{i}]", refuse_unknown=refuse_unknown)
    elif refuse_unknown and isinstance(value, str) and value in UNKNOWN_MARKERS:
        raise ValueError(f"{path} is {value!r}; a handoff needs a recorded value")


def check_body(manifest: Mapping[str, Any], *, refuse_unknown: bool) -> None:
    for name in REQUIRED_SECTIONS:
        if name not in manifest:
            raise ValueError(f"manifest.{name} is missing")
    for name, body in manifest.items():
        if not isinstance(body, Mapping):
            raise ValueError(f"manifest.{name} is {type(body).__name__}, not a mapping")
        for field in sorted(_SECTION_TYPES[name].__required_keys__):
            if field not in body:
                raise ValueError(f"manifest.{name}.{field} is missing")
            if body[field] is None:
                raise ValueError(f"manifest.{name}.{field} is None")
        _walk(body, f"manifest.{name}", refuse_unknown=refuse_unknown)


def require_manifest(meta: Mapping[str, Any], *, context: ManifestContext) -> Manifest:
    """Return ``meta["manifest"]``; refuse an absent or malformed one in every context.

    ``handoff`` also refuses a ``defaulted``, ``unavailable`` or ``unresolved`` value; for a
    manifest the converter wrote (it carries ``converted``) the refusal names those fields
    and says the file is a converted checkpoint. ``resume`` and ``infer`` accept them.
    """
    if context not in CONTEXTS:
        raise ValueError(f"manifest context {context!r} is not one of {list(CONTEXTS)}")
    if "manifest" not in meta:
        raise ValueError(f"a {context} needs meta['manifest']; this checkpoint has none")
    manifest = meta["manifest"]
    check_sections(manifest, source="meta['manifest']")
    converted = manifest.get("converted")
    try:
        check_body(manifest, refuse_unknown=context == "handoff")
    except ValueError as exc:
        if converted is None:
            raise
        raise ValueError(
            f"{exc}. This is a converted checkpoint (from schema {converted['from_schema']}); "
            f"the converter could not recover {converted['defaulted']}, so it cannot be handed "
            "off. Retrain it, or hand off a schema-2 checkpoint a run wrote."
        ) from exc
    return cast(Manifest, manifest)


def recorded_fingerprint(meta: Mapping[str, Any]) -> str | None:
    """The run's config fingerprint, or ``None`` when the manifest holds a marker instead."""
    value = (meta.get("manifest") or {}).get("run", {}).get("config_fingerprint")
    return None if not value or value in UNKNOWN_MARKERS else value


__all__ = [
    "CONTEXTS",
    "DECLARED_NONE",
    "DEFAULTED",
    "MANIFEST_SECTIONS",
    "REQUIRED_SECTIONS",
    "UNAVAILABLE",
    "UNKNOWN_MARKERS",
    "UNRESOLVED",
    "CalibrationSection",
    "ConvertedSection",
    "DataSection",
    "ExportSection",
    "GroupStat",
    "LifecycleSection",
    "Manifest",
    "ManifestContext",
    "ParentRef",
    "RunSection",
    "check_body",
    "check_sections",
    "recorded_fingerprint",
    "require_manifest",
]
