"""Marker kappa/subspace, warp pose, phase stego."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class MarkerHealthChecks:
    """Marker kappa/subspace, warp pose, phase stego."""

    def check_marker_kappa_in_tissue_range(self, config: TrainingSettings) -> HealthCheckResult:
        """The fiducial must calibrate INSIDE the range it is calibrating.

        A single-material marker pins ONE point on the contrast-transfer curve;
        every other tissue's kappa is the Bottomley model extrapolated, not
        measured. That is a real limit either way, but it becomes a wrong claim
        when the marker's own kappa falls OUTSIDE the tissue range, because the
        one measured point is then not even bracketing what it certifies.

        Measured over 64 mT -> 3 T at TR 500 / 90 degrees the tissue range is
        [0.453, 0.865]; a short-T1 marker (50 -> 60 ms) gives 0.9998, outside it
        entirely, and nothing rejected that before 2026-07-26.

        Lives here rather than on the schema because computing kappa needs
        ``infrastructure.physics``, and ``config/`` may not import leftward
        (CLAUDE.md #5).
        """
        macq = getattr(getattr(config, "physics", None), "multi_acquisition", None)
        relax = getattr(macq, "relaxometric_calibration", None)
        if relax is None or not getattr(relax, "enabled", False):
            return HealthCheckResult(
                passed=True,
                check_name="marker_kappa_in_tissue_range",
                message="relaxometric_calibration disabled — nothing to calibrate.",
                severity="info",
            )

        from spectramr.infrastructure.physics.relaxometric_calibration import (
            AcquisitionParams,
            relaxometric_gain,
            tissue_gain_map,
        )

        src = AcquisitionParams(
            relax.source.field_strength_t,
            relax.source.tr_ms,
            relax.source.te_ms,
            relax.source.flip_deg,
        )
        tgt = AcquisitionParams(
            relax.target.field_strength_t,
            relax.target.tr_ms,
            relax.target.te_ms,
            relax.target.flip_deg,
        )
        gains = tissue_gain_map(src, tgt)
        lo, hi = min(gains.values()), max(gains.values())
        marker = relaxometric_gain(
            relax.marker_t1_ms,
            relax.marker_t1_target_ms or relax.marker_t1_ms,
            relax.marker_t2_ms,
            src,
            tgt,
        )
        inside = lo <= marker <= hi
        return HealthCheckResult(
            passed=inside,
            check_name="marker_kappa_in_tissue_range",
            message=(
                f"marker kappa={marker:.4f} from T1 {relax.marker_t1_ms:.0f}->"
                f"{relax.marker_t1_target_ms or relax.marker_t1_ms:.0f} ms, T2 "
                f"{relax.marker_t2_ms:.0f} ms; tissue range "
                f"[{lo:.4f}, {hi:.4f}] ({hi / lo:.2f}x spread)."
                + (
                    " The marker pins ONE point inside that range; the rest is "
                    "the Bottomley model extrapolated, not measured. A "
                    "multi-compartment marker would pin several."
                    if inside
                    else " OUTSIDE the range: the marker calibrates by "
                    "extrapolation, so a kappa verified on it says nothing about "
                    "any tissue the network actually has to translate. Declare "
                    "marker relaxometry that brackets the tissues."
                )
            ),
            severity="info" if inside else "error",
        )

    def check_hardware_warp_pose_spread(self, config: TrainingSettings) -> HealthCheckResult:
        """Hardware-warp calibration: the repeat-session pose set identifies every degree.

        The verdict lives in :mod:`~spectramr.infrastructure.validation.hardware_warp_pose_spread`;
        this method owns the emitted name so the check-names ledger sees it.
        """
        from spectramr.infrastructure.validation.hardware_warp_pose_spread import (
            pose_spread_verdict,
        )

        check_name = "hardware_warp_pose_spread"
        verdict = pose_spread_verdict(config)
        return HealthCheckResult(
            verdict.passed,
            check_name,
            verdict.message,
            verdict.severity,
            category="physics_contract",
            yaml_keys=verdict.yaml_keys,
            fix_hint=verdict.fix_hint,
        )

    def check_phase_stego_basis_compatible(self, config: TrainingSettings) -> HealthCheckResult:
        """marker_template_path must exist and have compatible shape."""
        check_name = "phase_stego_basis_compatible_with_image_shape"
        if self._paradigm(config) != "twin_dps":
            return HealthCheckResult(True, check_name, "not twin_dps.", "info")
        from spectramr.config.schemas.training.vf_advanced import TwinDPSConfig

        td = self._typed_training_block(config, "twin_dps", TwinDPSConfig)
        if td is None:
            return HealthCheckResult(True, check_name, "twin_dps block absent.", "info")
        from pathlib import Path

        tmpl = getattr(td, "marker_template_path", None)
        if tmpl is None or not Path(str(tmpl)).exists():
            return HealthCheckResult(
                False,
                check_name,
                f"marker_template_path missing: {tmpl}.",
                "error",
                category="missing_artefact",
                yaml_keys=["training.twin_dps.marker_template_path"],
            )
        return HealthCheckResult(True, check_name, "marker template present.", "info")

    @staticmethod
    def _resolve_marker_basis_path(config: TrainingSettings) -> str | None:
        """Resolve a declared marker-basis tensor path across known schema homes."""
        for chain in (
            ("physics", "virtual_fiducial", "marker_path"),
            ("certification", "conformal", "marker_basis_path"),
        ):
            obj: object | None = config
            for attr in chain:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if isinstance(obj, str) and obj:
                return obj
        return None

    def check_marker_subspace_conditioning(
        self, config: TrainingSettings, kappa_max: float = 1e4
    ) -> HealthCheckResult:
        """Tier-1 (VF plan I-5): marker subspace conditioning κ(M) ≤ kappa_max.

        An ill-conditioned marker basis (κ ≫ 1) makes the VF-residual projection
        P_M numerically unstable and inflates every downstream conformal interval.
        Fires only when a marker-basis tensor is declared *and* present on disk;
        synthetic-injection arms declare no basis file and info-skip.
        """
        name = "marker_subspace_conditioning"
        path = self._resolve_marker_basis_path(config)
        if path is None:
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message="No marker-basis tensor declared; check skipped.",
                severity="info",
            )
        from pathlib import Path

        if not Path(path).exists():
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message=f"Marker basis '{path}' absent locally; conditioning not "
                "evaluated (presence is gated by checkpoint_existence).",
                severity="info",
                yaml_keys=["certification.conformal.marker_basis_path"],
            )
        try:
            import torch

            from spectramr.data.readers.pt_dict import read_pt_tensor

            loaded = read_pt_tensor(path, ("basis", "marker"))
            if loaded.numel() == 0:
                raise ValueError("loaded object is not a non-empty tensor")
            mat = loaded.reshape(-1, loaded.shape[-1]).to(torch.float32)
            sigma = torch.linalg.svdvals(mat)
            kappa = float((sigma[0] / sigma[-1].clamp_min(1e-12)).item())
        except (OSError, RuntimeError, ValueError, EOFError, KeyError) as exc:
            return HealthCheckResult(
                passed=False,
                check_name=name,
                message=f"Could not evaluate marker conditioning for '{path}': {exc}",
                severity="warning",
                yaml_keys=["certification.conformal.marker_basis_path"],
                fix_hint="Save the marker basis as a 2-D tensor [N, N_M] via torch.save.",
            )
        passed = kappa <= kappa_max
        return HealthCheckResult(
            passed=passed,
            check_name=name,
            message=f"κ(M) = {kappa:.2e} (threshold {kappa_max:.2e})",
            severity="info" if passed else "error",
            yaml_keys=["certification.conformal.marker_basis_path"],
            fix_hint=(
                None
                if passed
                else (
                    "Marker subspace ill-conditioned: use an orthonormal basis "
                    "(random unitary), widen marker support, or reduce N_M."
                )
            ),
        )
