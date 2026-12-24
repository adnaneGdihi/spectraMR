"""Operator-ID config, MCGI invariance."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class OperatorIdHealthChecks:
    """Operator-ID config, MCGI invariance."""

    def check_operator_id_config(self, config: TrainingSettings) -> list[HealthCheckResult]:
        """Tier-1 checks for the operator-identification paradigm (Proposal 1).

        Only fires when ``training.operator_id`` is present. Validates that:

        * every ``mode_dictionary`` entry resolves to a generator adapter;
        * ``1 <= covariance_rank < N_pixels``;
        * ``bch_order`` is implemented (1, 2 or 3);
        * ``1 <= krylov_dim <= N_pixels`` (WARNING when large vs the image).
        """
        results: list[HealthCheckResult] = []
        training = getattr(config, "training", None)
        op = getattr(training, "operator_id", None) if training else None
        if op is None:
            return results

        # ``operator_id`` may be a dict (extra="allow" on the training schema)
        # or a typed model — normalise field access either way.
        def _get(name: str, default=None):
            if isinstance(op, dict):
                return op.get(name, default)
            return getattr(op, name, default)

        mode_dictionary = _get("mode_dictionary", ()) or ()
        covariance_rank = int(_get("covariance_rank", 8) or 8)
        bch_order = int(_get("bch_order", 2) or 2)
        krylov_dim = int(_get("krylov_dim", 30) or 30)

        # N_pixels = C * H * W from the model/data geometry.
        try:
            patch = list(config.data.sampling.patch_size or [])
            spatial = [int(s) for s in patch[:2]] if len(patch) >= 2 else [64, 64]
            channels = int(getattr(config.model, "in_channels", 1) or 1)
            n_pixels = max(1, channels * spatial[0] * spatial[1])
        except Exception:
            n_pixels = 64 * 64

        # 1) operator_basis_registered
        try:
            from spectramr.infrastructure.physics.degradation_generators import (
                GENERATOR_ADAPTERS,
            )

            missing = [m for m in mode_dictionary if m not in GENERATOR_ADAPTERS]
        except Exception as exc:  # pragma: no cover — import guard
            missing = []
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="operator_basis_registered",
                    message=f"generator registry unavailable for validation ({exc}).",
                    severity="info",
                    category="operator_id",
                )
            )
        if mode_dictionary:
            results.append(
                HealthCheckResult(
                    passed=not missing,
                    check_name="operator_basis_registered",
                    message=(
                        f"all {len(mode_dictionary)} modes resolve to generator adapters."
                        if not missing
                        else f"unregistered modes: {missing}."
                    ),
                    severity="error" if missing else "info",
                    category="operator_id",
                    yaml_keys=["training.operator_id.mode_dictionary"],
                    fix_hint=(
                        "Register an adapter in "
                        "infrastructure.physics.degradation_generators or remove "
                        "the unknown mode."
                        if missing
                        else None
                    ),
                )
            )

        # 2) covariance_rank_bound
        rank_ok = 1 <= covariance_rank < n_pixels
        results.append(
            HealthCheckResult(
                passed=rank_ok,
                check_name="covariance_rank_bound",
                message=(
                    f"covariance_rank={covariance_rank} ∈ [1, {n_pixels})."
                    if rank_ok
                    else f"covariance_rank={covariance_rank} must satisfy 1 <= r < N_pixels={n_pixels}."
                ),
                severity="info" if rank_ok else "error",
                category="operator_id",
                yaml_keys=["training.operator_id.covariance_rank"],
                fix_hint=None if rank_ok else f"Set 1 <= covariance_rank < {n_pixels}.",
            )
        )

        # 3) bch_order_supported
        order_ok = bch_order in (1, 2, 3)
        results.append(
            HealthCheckResult(
                passed=order_ok,
                check_name="bch_order_supported",
                message=(
                    f"bch_order={bch_order} is implemented."
                    if order_ok
                    else f"bch_order={bch_order} unsupported (only 1, 2, 3 implemented)."
                ),
                severity="info" if order_ok else "error",
                category="operator_id",
                yaml_keys=["training.operator_id.bch_order"],
                fix_hint=None if order_ok else "Set bch_order to 1, 2 or 3.",
            )
        )

        # 4) krylov_dim_valid
        krylov_ok = 1 <= krylov_dim <= n_pixels
        krylov_large = krylov_dim > max(1, n_pixels // 4)
        if not krylov_ok:
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="krylov_dim_valid",
                    message=f"krylov_dim={krylov_dim} must satisfy 1 <= m <= N_pixels={n_pixels}.",
                    severity="error",
                    category="operator_id",
                    yaml_keys=["training.operator_id.krylov_dim"],
                    fix_hint=f"Set 1 <= krylov_dim <= {n_pixels}.",
                )
            )
        elif krylov_large:
            results.append(
                HealthCheckResult(
                    passed=False,
                    check_name="krylov_dim_valid",
                    message=(
                        f"krylov_dim={krylov_dim} is large relative to N_pixels={n_pixels}; "
                        "the Krylov action will be expensive."
                    ),
                    severity="warning",
                    category="operator_id",
                    yaml_keys=["training.operator_id.krylov_dim"],
                    fix_hint="Reduce krylov_dim; 20-40 is typical for stiff generators.",
                )
            )
        else:
            results.append(
                HealthCheckResult(
                    passed=True,
                    check_name="krylov_dim_valid",
                    message=f"krylov_dim={krylov_dim} ∈ [1, {n_pixels}].",
                    severity="info",
                    category="operator_id",
                )
            )

        return results

    def check_mcgi_invariance_declared(self, config: TrainingSettings) -> HealthCheckResult:
        """Tier-1 for MCGI (bundle M2): the encoder's ``model_kwargs`` validate at load time.

        ``MCGIConfig`` owns the knobs; this check runs it on the declared
        ``model_kwargs`` so an illegal value (``hard_rank_eval: false``, the retired
        ``soft_rank_temperature``, an unknown key) is an ERROR before the build.
        ``rank_transform: false`` is the declared non-invariant control and is info.
        """
        from pydantic import ValidationError

        from spectramr.config.schemas.training.mcgi import MCGIConfig

        name = "mcgi_invariance_declared"
        model = getattr(config, "model", None)
        if str(getattr(model, "model_type", "") or "") != "mcgi_encoder":
            return HealthCheckResult(
                passed=True,
                check_name=name,
                message="Arm does not select mcgi_encoder; check skipped.",
                severity="info",
                category="mcgi",
            )
        kwargs = dict(getattr(model, "model_kwargs", None) or {})
        try:
            mcgi = MCGIConfig(**kwargs)
        except ValidationError as exc:
            return HealthCheckResult(
                passed=False,
                check_name=name,
                message=f"mcgi_encoder model_kwargs are invalid: {exc.errors()[0]['msg']}",
                severity="error",
                category="mcgi",
                yaml_keys=["model.model_kwargs"],
                fix_hint="Declare only the MCGIConfig fields, with hard_rank_eval: true.",
            )
        return HealthCheckResult(
            passed=True,
            check_name=name,
            message=(
                "mcgi_encoder runs the exact midrank; G_+ invariance holds by construction."
                if mcgi.rank_transform
                else "mcgi_encoder with rank_transform=false: the non-invariant control."
            ),
            severity="info",
            category="mcgi",
            yaml_keys=["model.model_kwargs.rank_transform"],
        )
