"""Stage A residual calibration artifact: key, save, load and key check (``SPEC_PHASE6_STAGE_A.md`` §3).

The kappa table is fitted by :mod:`.residual_calibration_fit` from the sums of
:mod:`.residual_calibration_sums`. Every open cell holds an explicit entry (a closed cell ``0.0``
with its reason), because the ``calibrated_gaussian`` provider refuses a missing key.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from spectramr.models.diffusion.null_space_residual import (
    cell_label,
    open_cells,
    validate_gap_edges,
)
from spectramr.models.diffusion.residual_scales import kappa_key

__all__ = [
    "ARTIFACT_SUFFIX",
    "CALIBRATED_CONTRASTS",
    "MAX_FIT_COND",
    "MAX_REL_SE",
    "MIN_CELL_SLICES",
    "MIN_JACKKNIFE_GROUPS",
    "SUM_PARTS",
    "UNIT_PART",
    "CalibrationKey",
    "ResidualCalibration",
    "calibration_pass_settings",
    "calibration_path",
    "checkpoint_sha256",
    "load_residual_calibration",
    "read_residual_calibration",
    "save_residual_calibration",
]

ARTIFACT_SUFFIX = ".residual_calibration.json"
ARTIFACT_VERSION = 5
MIN_CELL_SLICES = 20
#: A cross-cell unit-spread matrix worse conditioned than this is refused (typical ~226).
MAX_FIT_COND = 1e4
#: A cell whose jackknife SE exceeds this fraction of its kappa is closed as kappa_uncertain.
MAX_REL_SE = 0.1
MIN_JACKKNIFE_GROUPS = 8
#: FLAIR has K = 2 repetitions, so only T1 and T2 can be calibrated; keyed by name.
CALIBRATED_CONTRASTS: frozenset[str] = frozenset({"T1", "T2"})
COIL_BASES: tuple[str, ...] = ("raw", "whitened")
#: Per-cell sums ``<kappa_key>|<part>``; the unit-spread matrix ``<kappa_key out>|unit<-<cell in>``
#: (energy landing in the out cell from a unit draw restricted to the in cell). Sigma check:
#: ``sigma|<ring>/<contrast>/R<a>|<part>``.
SUM_PARTS: tuple[str, ...] = ("cross", "slices", "ma", "mm")
UNIT_PART = "unit<-"
SIGMA_PARTS: tuple[str, ...] = ("diff2", "noise")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REFIT = "run `spectramr infer --calibrate-residual` on this checkpoint"


def _number(name: str, value: object, *, integer: bool = False) -> float:
    kinds = (int,) if integer else (int, float)
    if isinstance(value, bool) or not isinstance(value, kinds) or not math.isfinite(value):
        raise ValueError(f"CalibrationKey.{name} must be a finite number, got {value!r}.")
    return value


@dataclass(frozen=True)
class CalibrationKey:
    """Everything a kappa table is valid for; every field must match at load."""

    checkpoint_sha256: str
    horizon: int
    contrasts: tuple[str, ...]
    accelerations: tuple[float, ...]
    gap_edges: tuple[int, ...]
    num_coils: int
    coil_basis: Literal["raw", "whitened"]
    gate_tau: float
    mask_family: str
    matrix_size: tuple[int, int]

    def __post_init__(self) -> None:
        if not isinstance(self.checkpoint_sha256, str) or not _SHA256.fullmatch(
            self.checkpoint_sha256
        ):
            raise ValueError(
                f"checkpoint_sha256 must be 64 lowercase hex, got {self.checkpoint_sha256!r}."
            )
        if _number("horizon", self.horizon, integer=True) < 1:
            raise ValueError(f"CalibrationKey.horizon must be >= 1, got {self.horizon!r}.")
        contrasts = tuple(self.contrasts)
        if not contrasts or len(set(contrasts)) != len(contrasts):
            raise ValueError(f"contrasts must be distinct and non-empty, got {self.contrasts!r}.")
        if not set(contrasts) <= CALIBRATED_CONTRASTS:
            raise ValueError(
                f"contrasts {contrasts!r}: only {sorted(CALIBRATED_CONTRASTS)} can be calibrated, "
                "by name (FLAIR has two repetitions)."
            )
        accels = tuple(float(_number("accelerations", a)) for a in self.accelerations)
        if not accels or any(a <= 0 for a in accels) or len(set(accels)) != len(accels):
            raise ValueError(f"accelerations must be distinct and > 0, got {self.accelerations!r}.")
        if _number("num_coils", self.num_coils, integer=True) < 1:
            raise ValueError(f"CalibrationKey.num_coils must be >= 1, got {self.num_coils!r}.")
        if self.coil_basis not in COIL_BASES:
            raise ValueError(f"coil_basis must be one of {COIL_BASES}, got {self.coil_basis!r}.")
        if _number("gate_tau", self.gate_tau) <= 0:
            raise ValueError(f"CalibrationKey.gate_tau must be > 0, got {self.gate_tau!r}.")
        if not isinstance(self.mask_family, str) or not self.mask_family:
            raise ValueError(f"mask_family must be a non-empty name, got {self.mask_family!r}.")
        size = tuple(self.matrix_size)
        if len(size) != 2 or any(_number("matrix_size", n, integer=True) < 1 for n in size):
            raise ValueError(f"matrix_size must be (H, W) ints >= 1, got {self.matrix_size!r}.")
        # Normalised so a JSON round trip or another order compares equal.
        object.__setattr__(self, "contrasts", tuple(sorted(contrasts)))
        object.__setattr__(self, "accelerations", tuple(sorted(accels)))
        object.__setattr__(self, "gap_edges", validate_gap_edges(tuple(self.gap_edges)))
        object.__setattr__(self, "gate_tau", float(self.gate_tau))
        object.__setattr__(self, "matrix_size", size)

    def cell_keys(self) -> tuple[str, ...]:
        """Every kappa key the artifact must hold: open cells x contrasts x accelerations."""
        labels = [cell_label(c, self.gap_edges) for c in open_cells(self.gap_edges)]
        return tuple(
            kappa_key(cell, name, accel)
            for name in self.contrasts
            for accel in self.accelerations
            for cell in labels
        )


@dataclass(frozen=True)
class ResidualCalibration:
    """The fitted kappa table, closed-cell reasons and what the fit was made from."""

    key: CalibrationKey
    #: Delivered kappa (the provider reads it) and the joint-fit estimate (diagnostic only).
    kappa: dict[str, float]
    kappa_joint: dict[str, float]
    closed_reason: dict[str, str]
    mu_slope: dict[str, float]
    sigma_check: dict[str, float]
    slices: dict[str, int]
    #: ``cond(U)`` of the active cells per ``U/<contrast>/R<a>``, and ``(U kappa - cross) / U_cc``.
    fit_cond: dict[str, float]
    fit_residual: dict[str, float]
    #: Delete-one-group jackknife SE of each delivered kappa and of each joint-fit kappa, and the
    #: closure threshold both are gated on.
    kappa_se: dict[str, float]
    kappa_se_joint: dict[str, float]
    max_rel_se: float
    #: Distinct jackknife groups and what one is (``"subject"`` on a real split).
    jackknife_groups: int
    grouping_unit: str
    min_cell_slices: int
    calibration_index_path: str


def calibration_path(checkpoint: str | Path) -> Path:
    """``<checkpoint>.residual_calibration.json`` beside the checkpoint (the suffix is appended)."""
    checkpoint = Path(checkpoint)
    return checkpoint.with_name(checkpoint.name + ARTIFACT_SUFFIX)


def checkpoint_sha256(checkpoint: str | Path) -> str:
    """Hex sha256 of the checkpoint file, read in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(checkpoint).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_residual_calibration(calibration: ResidualCalibration, path: str | Path) -> Path:
    """Write the artifact as strict JSON (no NaN), atomically: a reader never sees half a file."""
    payload = {"version": ARTIFACT_VERSION, **dataclasses.asdict(calibration)}
    path = Path(path)
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def read_residual_calibration(path: str | Path) -> ResidualCalibration:
    """Parse the artifact at ``path`` (version, fields, key); raises on anything unreadable.

    Validates the file on its own; :func:`load_residual_calibration` also checks it against
    the key a pass needs.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no residual calibration at {path}: {_REFIT}.")
    try:
        payload = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"residual calibration {path} is not valid JSON ({exc}); {_REFIT}.") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"residual calibration {path} is not a JSON object; {_REFIT}.")
    try:
        return _from_payload(payload)
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"residual calibration {path}: {exc}; {_REFIT}.") from exc


def _from_payload(payload: dict[str, Any]) -> ResidualCalibration:
    if payload.get("version") != ARTIFACT_VERSION:
        raise ValueError(f"artifact version {payload.get('version')!r} != {ARTIFACT_VERSION}.")
    fields = {f.name for f in dataclasses.fields(ResidualCalibration)}
    if set(payload) - {"version"} != fields:
        raise ValueError(
            f"artifact fields {sorted(set(payload) - {'version'})} != {sorted(fields)}."
        )
    body = {k: v for k, v in payload.items() if k != "version"}
    return ResidualCalibration(**{**body, "key": CalibrationKey(**body["key"])})


def load_residual_calibration(path: str | Path, expected: CalibrationKey) -> ResidualCalibration:
    """Read the artifact at ``path``; raises when it is missing or any key field differs."""
    path = Path(path)
    calibration = read_residual_calibration(path)
    for field in dataclasses.fields(CalibrationKey):
        found, want = getattr(calibration.key, field.name), getattr(expected, field.name)
        if found != want:
            why = " (the checkpoint changed since calibration)" * (
                field.name == "checkpoint_sha256"
            )
            raise ValueError(
                f"residual calibration {path} was fitted for {field.name}={found!r}, the pass "
                f"needs {want!r}{why}; {_REFIT}."
            )
    if set(calibration.kappa) != set(expected.cell_keys()):
        raise ValueError(f"residual calibration {path} does not hold every open cell; {_REFIT}.")
    bad = [
        k
        for k, v in calibration.kappa.items()
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
    ]
    if bad:
        raise ValueError(
            f"residual calibration {path}: kappa not finite >= 0 at {sorted(bad)[:4]}."
        )
    return calibration


def calibration_pass_settings(settings: Any) -> Any:
    """The settings a ``--calibrate-residual`` pass runs under: validation on the calibration split.

    The manifests must be verified disjoint by subject first (the schema only compares path
    strings; an unverifiable report refuses too); the split is then built exactly as the test
    split is. The strategy accumulates the sums and writes the artifact at the end of the pass.
    """
    from spectramr.infrastructure.builders.directors.test_split import (
        assert_calibration_split_verified,
        config_for_calibration_split,
    )

    assert_calibration_split_verified(settings)
    contrasts = settings.data.pairing.contrasts
    if not contrasts or not set(contrasts) <= CALIBRATED_CONTRASTS:
        raise ValueError(
            f"data.pairing.contrasts={contrasts!r}: a calibration keys by contrast name and only "
            f"{sorted(CALIBRATED_CONTRASTS)} can be calibrated (FLAIR has two repetitions); "
            "declare data.pairing.contrasts: [T1, T2]."
        )
    return config_for_calibration_split(settings)
