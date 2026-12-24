"""Frozen-parameter orchestrator: identify the hardware warp from a repeat-session pose set.

No learned parameters. The strategy walks under the standard training harness -- the
``QualityMatchingStrategy`` precedent -- and its deliverable is the warp artifact of
:mod:`spectramr.data.hardware_warp_artifacts`, not a checkpoint. Every knob of
``training.*`` is read, validated and stamped at construction, where the fit also runs once and
is loaded into the arm's operator; every training step returns an exactly-zero differentiable
loss so the harness's backward/step cycle stays valid while nothing moves.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

import torch

from spectramr.data.hardware_warp_artifacts import (
    load_pair_residuals,
    load_pose_set,
    write_artifact,
)
from spectramr.infrastructure.physics.hardware_warp_calibration import calibrate_hardware_warp
from spectramr.infrastructure.physics.hardware_warp_holdout import (
    held_out_report,
    split_pairs_by_subject,
)
from spectramr.models.generators.hardware_warp_operator import HardwareWarpOperator

from .reconstruction import ReconstructionTrainingStrategy

logger = logging.getLogger(__name__)

__all__ = [
    "HardwareWarpCalibrationStrategy",
    "HardwareWarpKnobs",
    "require_hardware_warp_config",
    "run_hardware_warp_calibration",
]

_FIELDS = (
    "max_degree",
    "min_degree",
    "ball_radius_mm",
    "basis_points_per_axis",
    "identifiability_floor",
    "pose_set_path",
    "artifact_path",
    "readout_term",
    "unit_id",
    "software_version",
)


@dataclass(frozen=True)
class HardwareWarpKnobs:
    """The resolved ``training.*`` knobs of one calibration arm."""

    max_degree: int
    min_degree: int
    ball_radius_mm: float
    basis_points_per_axis: int
    identifiability_floor: float
    pose_set_path: Path
    artifact_path: Path
    readout_term: str
    unit_id: str
    software_version: str
    holdout_subject: str | None = None


def holdout_subject_from_split(config: Any) -> str | None:
    """The subject ``data.split`` holds out of the fit, or ``None`` when it declares no fold.

    The framework's ``split.type: loso_subject`` is honoured by its ``holdout_subject`` id only.
    Its ``loso_fold`` indexes the manifest's sorted subject list, which the data pipeline also
    reads for this arm's substrate loader, while the calibration's subjects are the pose set's;
    one index would name two different subjects, so it is refused rather than reinterpreted.
    """
    split = getattr(config.data, "split", None)
    if split is None or getattr(split, "type", None) != "loso_subject":
        return None
    if getattr(split, "loso_fold", None) is not None:
        raise ValueError(
            "data.split.loso_fold indexes the manifest's subjects, not the pose set's, so the "
            "same fold would name two subjects; declare data.split.holdout_subject by id"
        )
    holdout = getattr(split, "holdout_subject", None)
    if not isinstance(holdout, str) or not holdout:
        raise ValueError("data.split.type=loso_subject requires data.split.holdout_subject")
    return holdout


def require_hardware_warp_config(config: Any) -> HardwareWarpKnobs:
    """Resolve ``config.training.hardware_warp_calibration`` into knobs, or RAISE.

    The block's schema owns every bound and the readout-term contract; what it cannot know is
    whether the pose set exists on this host.
    """
    training = getattr(config, "training", None)
    if training is None:
        raise ValueError("config.training is required by HardwareWarpCalibrationStrategy")
    block = getattr(training, "hardware_warp_calibration", None)
    if block is None:
        raise ValueError(
            "HardwareWarpCalibrationStrategy requires the training.hardware_warp_calibration "
            "block (pose_set_path, artifact_path, unit_id, software_version are mandatory)"
        )
    if not block.pose_set_path.is_file():
        raise FileNotFoundError(
            f"training.hardware_warp_calibration.pose_set_path resolved to {block.pose_set_path}, "
            "which is not a file. The calibration cannot run without the repeat-session pose set."
        )
    return HardwareWarpKnobs(
        **{f: getattr(block, f) for f in _FIELDS},
        holdout_subject=holdout_subject_from_split(config),
    )


def run_hardware_warp_calibration(knobs: HardwareWarpKnobs) -> dict[str, Any]:
    """Load the pose set and residuals, fit, certify against the floor, write the artifact.

    The floor is enforced on the artifact's own ``constant_per_degree`` -- the certificate the
    fit was made under -- and a degree below it raises before anything is written, because an
    unidentifiable block would be reported as a measured warp. With ``holdout_subject`` the fit
    excludes that subject's pairs and the artifact's ``held_out`` reports their residual before
    and after the fitted commutator; that number is reported, never judged, here.
    """
    pose_set = load_pose_set(knobs.pose_set_path)
    residuals = load_pair_residuals(pose_set, knobs.pose_set_path.parent)
    held_pairs: list[dict[str, Any]] = []
    held_residuals: list[Any] = []
    if knobs.holdout_subject is not None:
        pose_set, residuals, held_pairs, held_residuals = split_pairs_by_subject(
            pose_set, residuals, knobs.holdout_subject
        )
    artifact = calibrate_hardware_warp(
        pose_set,
        residuals,
        max_degree=knobs.max_degree,
        min_degree=knobs.min_degree,
        ball_radius_mm=knobs.ball_radius_mm,
        basis_points_per_axis=knobs.basis_points_per_axis,
        unit_id=knobs.unit_id,
        software_version=knobs.software_version,
    )
    below = {
        degree: value
        for degree, value in artifact["constant_per_degree"].items()
        if value < knobs.identifiability_floor
    }
    if below:
        raise ValueError(
            f"identifiability constant below the floor {knobs.identifiability_floor:g} for "
            f"degree(s) {below}: the pose set does not determine those blocks. Add repeat "
            "sessions with a different head pose or lower training.hardware_warp_calibration.max_degree."
        )
    if held_pairs:
        artifact["held_out"] = held_out_report(artifact, held_pairs, held_residuals)
    path = write_artifact(artifact, knobs.artifact_path)
    logger.info(
        "HardwareWarpCalibration: %d pairs, constant per degree %s (floor %g), %d coefficients "
        "written to %s; held out %s",
        artifact["n_pairs"],
        artifact["constant_per_degree"],
        knobs.identifiability_floor,
        len(artifact["coeffs"]),
        path,
        artifact["held_out"],
    )
    return artifact


class HardwareWarpCalibrationStrategy(ReconstructionTrainingStrategy):
    """Identify the scanner's hardware warp from repeat-session commutators.

    A frozen-parameter orchestrator: it LEARNS NOTHING. Construction resolves and stamps every
    knob, runs :func:`run_hardware_warp_calibration` once and loads the fit into the arm's
    :class:`HardwareWarpOperator`; every training step then returns an exactly-zero,
    differentiable loss. The fit runs at construction rather than on the first step because the
    substrate loader is a formality for this arm and may yield no batch at all (the Swoop
    volumes are smaller than the sibling arms' patch), and a step that never comes must not
    silently mean an artifact that is never written.
    """

    capabilities = replace(
        ReconstructionTrainingStrategy.capabilities,
        paradigm="hardware_warp_calibration",
        workflows=None,
        lifecycle_stage=None,
    )

    #: Loss ownership (issue #1918): computes no loss term and folds nothing.
    inline_losses: ClassVar[frozenset[str]] = frozenset()
    folds_image_losses: ClassVar[bool] = False
    #: Builds no optimizer: the fit is loaded, nothing is stepped (core/parameter_free).
    builds_no_optimizer: ClassVar[bool] = True

    def _setup_strategy_specific_components(self) -> None:
        self._verify_strategy_config()
        self._knobs = require_hardware_warp_config(self.config)
        generator = self.env.generator
        if not isinstance(generator, HardwareWarpOperator):
            # The fit is loaded into the model, so a network here would be constructed, probed
            # and never touched by the calibration: the placeholder shape this arm used to have.
            raise TypeError(
                "hardware_warp_calibration needs model.model_type: hardware_warp_operator, got "
                f"{type(generator).__name__}; the strategy loads the fitted warp into it"
            )
        # Resolved knobs stamped into provenance (pitfall #15), then the fit's certificate,
        # pair count and hold-out report once the calibration has run.
        self.hardware_warp_provenance: dict[str, Any] = {
            k: str(v) if isinstance(v, Path) else v for k, v in asdict(self._knobs).items()
        }
        logger.info("HardwareWarpCalibrationStrategy knobs: %s", self.hardware_warp_provenance)
        self._artifact: dict[str, Any] = run_hardware_warp_calibration(self._knobs)
        generator.load_artifact_record(self._artifact)
        self.hardware_warp_provenance.update(
            constant_per_degree=self._artifact["constant_per_degree"],
            n_pairs=self._artifact["n_pairs"],
            n_basis=len(self._artifact["coeffs"]),
            held_out=self._artifact["held_out"],
        )
        logger.info(
            "HardwareWarpCalibrationStrategy: %d coefficients loaded into %s",
            len(self._artifact["coeffs"]),
            generator.name,
        )

    @property
    def artifact(self) -> dict[str, Any]:
        """The artifact written at construction."""
        return self._artifact

    def _zero_loss(self) -> torch.Tensor:
        """An exactly-zero loss that is still differentiable w.r.t. the model, so the harness's
        ``backward()`` has a graph to walk while no parameter moves."""
        params = [p for p in self.env.generator.parameters() if p.requires_grad]
        if not params:
            return torch.zeros((), requires_grad=True)
        return sum(p.sum() for p in params) * 0.0

    def _compute_losses_impl(
        self,
        input_batch: Any = None,
        target_batch: Any = None,
        epoch: int = 0,
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        return {"loss_total": self._zero_loss()}
