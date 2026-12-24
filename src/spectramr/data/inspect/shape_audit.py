"""Check each preprocessing variant's files against the shapes and dtypes its manifest declares.

The manifest is ``<dataset>_image/manifests/dataset_manifest.json`` from
``scripts/preprocessing/generate_variant_manifests.py``. Each variant there carries
``file_headers``: for every file, :func:`declare_headers` recorded either the arrays it stores
(key, shape, on-disk dtype), ``not_applicable`` with the reason no header could be read (no
registered reader, or a reader without a header-only path), or ``unreadable`` with the error.

:func:`audit_variant_manifest` re-reads the headers through ``read_headers`` (metadata only, no
voxel is decoded) and reports every file: ``ok``, ``n/a`` with its declared reason, or ``fail``
naming the file. A variant without ``file_headers``, a file on disk the manifest does not list,
a listed file that is missing or unreadable, and any key, shape or dtype drift are failures.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from spectramr.data.readers import read_headers, resolve_reader

HEADERS_FIELD = "file_headers"
MANIFEST_NAME = "dataset_manifest.json"
#: The variant directories the producer scans under ``<dataset>_image/``.
VARIANT_TYPES = (
    "coil_sensitivity",
    "kspace",
    "nifti_reconstructed",
    "normalized",
    "isotropic",
    "registered",
    "statistics",
    "manifests",
)

# What a reader raises on a file it cannot parse; anything else is a defect and propagates.
_READ_ERRORS = (OSError, ValueError, KeyError, ImportError)


def variant_files(variant_dir: Path) -> list[Path]:
    """The files of one variant directory, as the producer lists them and the audit expects them."""
    return sorted(
        f
        for f in variant_dir.glob("*")
        if f.is_file() and not f.name.startswith(".") and f.name != MANIFEST_NAME
    )


def declare_headers(path: Path) -> dict[str, Any]:
    """The manifest entry for one file: its arrays, or why none could be recorded."""
    try:
        resolve_reader(path)
    except ValueError:
        return {"not_applicable": f"no registered reader for {path.name}"}
    try:
        headers = read_headers(path)
    except NotImplementedError as exc:
        return {"not_applicable": str(exc)}
    except _READ_ERRORS as exc:
        return {"unreadable": f"{type(exc).__name__}: {exc}"}
    return {
        "arrays": [{"key": h.key, "shape": list(h.shape), "dtype": str(h.dtype)} for h in headers]
    }


@dataclass(frozen=True)
class FileFinding:
    variant: str
    path: str
    status: str  # ok | n/a | fail
    message: str = ""


@dataclass
class ShapeAuditReport:
    manifest_path: str
    findings: list[FileFinding] = field(default_factory=list)

    @property
    def failures(self) -> list[FileFinding]:
        return [f for f in self.findings if f.status == "fail"]


def _arrays(entries: list[dict[str, Any]]) -> dict[str | None, tuple[tuple[int, ...], str]]:
    return {e["key"]: (tuple(e["shape"]), e["dtype"]) for e in entries}


def _drift(path: Path, declared: dict, actual: dict) -> list[str]:
    out = [f"{path}: array {k!r} declared but not in the file" for k in declared.keys() - actual]
    out += [f"{path}: array {k!r} in the file but not declared" for k in actual.keys() - declared]
    for key in sorted(declared.keys() & actual, key=str):
        (shape, dtype), (want_shape, want_dtype) = actual[key], declared[key]
        label = "" if key is None else f" {key!r}"
        if shape != want_shape:
            out.append(f"{path}:{label} shape {shape}, manifest declares {want_shape}")
        if dtype != want_dtype:
            out.append(f"{path}:{label} dtype {dtype}, manifest declares {want_dtype}")
    return out


def _check_file(variant: str, path: Path, declared: Any) -> FileFinding:
    def fail(message: str) -> FileFinding:
        return FileFinding(variant, str(path), "fail", message)

    if not isinstance(declared, dict):
        return fail(f"{path}: malformed manifest entry {declared!r}")
    if not path.is_file():
        return fail(f"{path}: declared in the manifest but missing on disk")
    if "not_applicable" in declared:
        return FileFinding(variant, str(path), "n/a", f"{path}: {declared['not_applicable']}")
    if "unreadable" in declared:
        return fail(f"{path}: manifest records it unreadable ({declared['unreadable']})")
    if "arrays" not in declared:
        return fail(f"{path}: manifest entry declares no arrays: {declared!r}")
    try:
        headers = read_headers(path)
    except ImportError as exc:
        return fail(f"{path}: reader unavailable ({exc})")
    except (NotImplementedError, *_READ_ERRORS) as exc:
        return fail(f"{path}: unreadable ({type(exc).__name__}: {exc})")
    actual = {h.key: (tuple(h.shape), str(h.dtype)) for h in headers}
    drift = _drift(path, _arrays(declared["arrays"]), actual)
    return fail("; ".join(drift)) if drift else FileFinding(variant, str(path), "ok")


def audit_variant_manifest(manifest_path: Path) -> ShapeAuditReport:
    """Every file of every variant in one producer manifest, checked against its declaration."""
    manifest_path = Path(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    root = manifest_path.parent.parent  # <dataset>_image/, whatever cwd the producer ran in
    report = ShapeAuditReport(str(manifest_path))
    variants = manifest.get("variants")
    if not variants:
        report.findings.append(
            FileFinding("", str(manifest_path), "fail", f"{manifest_path}: declares no variants")
        )
        return report
    for name, variant in sorted(variants.items()):
        vdir = root / name
        declared = variant.get(HEADERS_FIELD)
        if declared is None:
            version = manifest.get("manifest_version", "unknown")
            report.findings.append(
                FileFinding(
                    name,
                    str(vdir),
                    "fail",
                    f"{vdir}: variant {name!r} declares no shapes or dtypes (manifest_version "
                    f"{version}); regenerate it with generate_variant_manifests.py",
                )
            )
            continue
        on_disk = {f.name for f in variant_files(vdir)} if vdir.is_dir() else set()
        for sub in sorted(d for d in vdir.glob("*") if d.is_dir()):
            report.findings.append(
                FileFinding(name, str(sub), "n/a", f"{sub}: subdirectory, not scanned")
            )
        for extra in sorted(on_disk - declared.keys()):
            report.findings.append(
                FileFinding(
                    name, str(vdir / extra), "fail", f"{vdir / extra}: on disk but not declared"
                )
            )
        for fname, entry in sorted(declared.items()):
            report.findings.append(_check_file(name, vdir / fname, entry))
    report.findings += _unlisted_variants(root, variants.keys())
    return report


def _unlisted_variants(root: Path, listed: Any) -> list[FileFinding]:
    """A scanned variant holding files the manifest omits fails; any other directory is n/a."""
    out: list[FileFinding] = []
    for vdir in sorted(d for d in root.glob("*") if d.is_dir() and d.name not in listed):
        if vdir.name not in VARIANT_TYPES:
            out.append(FileFinding(vdir.name, str(vdir), "n/a", f"{vdir}: not a scanned variant"))
        elif variant_files(vdir):
            out.append(
                FileFinding(
                    vdir.name, str(vdir), "fail", f"{vdir}: variant on disk, not in manifest"
                )
            )
    return out


def format_shape_report(reports: list[ShapeAuditReport]) -> str:
    """One line per file that is not ``ok``, then a count per status."""
    lines: list[str] = []
    counts = {"ok": 0, "n/a": 0, "fail": 0}
    for report in reports:
        for f in report.findings:
            counts[f.status] += 1
            if f.status != "ok":
                lines.append(f"{f.status.upper():5} [{f.variant}] {f.message}")
    lines.append(
        f"shape/dtype: {counts['ok']} ok, {counts['n/a']} not applicable, "
        f"{counts['fail']} failed across {len(reports)} manifest(s)"
    )
    return "\n".join(lines)


__all__ = [
    "HEADERS_FIELD",
    "MANIFEST_NAME",
    "VARIANT_TYPES",
    "FileFinding",
    "ShapeAuditReport",
    "audit_variant_manifest",
    "declare_headers",
    "format_shape_report",
    "variant_files",
]
