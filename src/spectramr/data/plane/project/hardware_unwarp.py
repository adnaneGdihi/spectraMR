"""``HardwareUnwarp`` as a Rust stage (``transforms::project::hardware_unwarp``). The artefact is JSON, read and validated by its one owner
(``hardware_warp_artifacts.load_artifact``); this shell refuses what the owner's constructor
refuses (a non-positive ``chunk_size``, a hold-one-subject-out fold), with its texts, and never
constructs the owner. The basis is built in Rust (``transforms::project::harmonic_basis``) from
``harmonic_coefficients``' SVD null space by a fixed-order Householder QR and a triangular solve,
because the owner's ``torch.linalg.qr`` gives other bits on AVX2 than on AVX-512 (a declared
float64-ulp change against the owner). The null space stays the owner's, since the artefact's
coefficients are fitted in it; it is node-stable only up to degree 4, so Rust refuses a higher
degree here and at plan time. The stage receives each degree block's exponents,
polynomial coefficients and artefact coefficients, and the centre. Per item everything is Rust:
the fixed-point inverse, the Jacobian and the trilinear pull-back (float64 and complex128 sampled
in float32; float16 refused by name)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from spectramr.data.chain.registry import register_transform
from spectramr.data.hardware_warp_artifacts import load_artifact
from spectramr.data.plane._native import native
from spectramr.data.plane.transform import NativeStage, Transform
from spectramr.data.stage_common.stage_keys import HARDWARE_UNWARP_INVERSE_ITERATIONS
from spectramr.infrastructure.physics.hardware_warp_commutator import (
    harmonic_coefficients,
    monomial_exponents,
)


def _blocks(artifact: dict[str, Any]) -> list[tuple[list, list[float], list[float]]]:
    """Per degree, in the artefact's canonical block order: exponents, the Rust-built
    orthonormalised polynomials, and that block's ``2l + 1`` artefact coefficients."""
    blocks, start = [], 0
    for degree in range(artifact["min_degree"], artifact["max_degree"] + 1):
        exps = monomial_exponents(degree).tolist()
        poly = native.plane_harmonic_block(
            artifact["basis_points_per_axis"],
            float(artifact["ball_radius_mm"]),
            exps,
            harmonic_coefficients(degree).flatten().tolist(),
        )
        n = 2 * degree + 1
        coeffs = [float(c) for c in artifact["coeffs"][start : start + n]]
        blocks.append((exps, poly, coeffs))
        start += n
    return blocks


@register_transform(
    "hardware_unwarp",
    randomness="none",
    placement="declared",
    produces=("hardware_warp_displacement",),
)
class HardwareUnwarp(NativeStage, Transform):
    _plane_stage = "HardwareUnwarp"
    INVERSE_ITERATIONS = HARDWARE_UNWARP_INVERSE_ITERATIONS

    def __init__(
        self,
        artifact_path: str | Path,
        image_key: str = "input",
        apply_jacobian: bool = False,
        displacement_key: str = "hardware_warp_displacement",
        chunk_size: int = 65536,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
        artifact = load_artifact(artifact_path)
        if artifact["held_out"] is not None:
            raise ValueError(
                f"{artifact_path} is a hold-one-subject-out fold (held out "
                f"{artifact['held_out']['subject_id']}); calibrate without data.split to "
                "produce the warp that images are corrected with"
            )
        self.artifact_path = str(artifact_path)
        self.unit_id = artifact["unit_id"]
        self.software_version = artifact["software_version"]
        self.image_key = image_key
        self.apply_jacobian = bool(apply_jacobian)
        self.displacement_key = displacement_key
        self.chunk_size = int(chunk_size)
        self._blocks = _blocks(artifact)
        self._center = [float(c) for c in artifact["center_mm"]]
        self.args_names = ["artifact_path", "image_key", "apply_jacobian", "displacement_key"]

    def _plane_options(self) -> dict[str, object]:
        return {
            "image_key": self.image_key,
            "apply_jacobian": self.apply_jacobian,
            "displacement_key": self.displacement_key,
            "chunk_size": self.chunk_size,
            "blocks": self._blocks,
            "center": self._center,
        }
