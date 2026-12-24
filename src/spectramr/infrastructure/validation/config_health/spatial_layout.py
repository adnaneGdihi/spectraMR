"""Pde grid, sfc, hilbert, slice axis."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class SpatialLayoutHealthChecks:
    """Pde grid, sfc, hilbert, slice axis."""

    def check_hilbert_square_pow_two(self, config: TrainingSettings) -> HealthCheckResult:
        """Hilbert-2D scan order requires square power-of-2 spatial dims."""
        model = getattr(config, "model", None)
        if model is None:
            return HealthCheckResult(
                passed=True,
                check_name="hilbert_square_pow_two",
                message="No model section.",
                severity="info",
            )
        kwargs = getattr(model, "model_kwargs", None) or {}
        if not isinstance(kwargs, dict):
            return HealthCheckResult(
                passed=True,
                check_name="hilbert_square_pow_two",
                message="model_kwargs is not a dict.",
                severity="info",
            )
        scan_mode = kwargs.get("scan_mode")
        if scan_mode != "hilbert_2d":
            return HealthCheckResult(
                passed=True,
                check_name="hilbert_square_pow_two",
                message=f"scan_mode={scan_mode!r} does not require Hilbert constraints.",
                severity="info",
            )
        spatial_shape = kwargs.get("spatial_shape")
        if not isinstance(spatial_shape, (list, tuple)) or len(spatial_shape) < 2:
            return HealthCheckResult(
                passed=False,
                check_name="hilbert_square_pow_two",
                message=(
                    "scan_mode='hilbert_2d' requires spatial_shape to be a 2D "
                    f"(or higher) list, got {spatial_shape!r}."
                ),
                severity="error",
                category="shape_mismatch",
                yaml_keys=["model.model_kwargs.spatial_shape"],
                fix_hint="Set spatial_shape: [N, N] where N is a power of 2.",
            )
        h, w = int(spatial_shape[0]), int(spatial_shape[1])
        is_pow2 = lambda n: (n > 0) and ((n & (n - 1)) == 0)  # noqa: E731
        if h != w or not is_pow2(h):
            return HealthCheckResult(
                passed=False,
                check_name="hilbert_square_pow_two",
                message=(
                    f"scan_mode='hilbert_2d' requires square power-of-2 spatial "
                    f"dims; got ({h}, {w})."
                ),
                severity="error",
                category="shape_mismatch",
                yaml_keys=[
                    "model.model_kwargs.spatial_shape",
                    "model.model_kwargs.scan_mode",
                ],
                fix_hint="Use spatial_shape: [N, N] with N in {16, 32, 64, 128, 256}.",
            )
        return HealthCheckResult(
            passed=True,
            check_name="hilbert_square_pow_two",
            message=f"spatial_shape ({h}, {w}) is square power-of-2.",
            severity="info",
        )

    def check_pde_synthetic_datasets(self, config: TrainingSettings) -> HealthCheckResult:
        """``dataset_type='pde_synthetic'`` requires either ``index_path`` or a ``datasets`` list."""
        data = getattr(config, "data", None)
        if data is None:
            return HealthCheckResult(
                passed=True,
                check_name="pde_synthetic_datasets",
                message="No data section.",
                severity="info",
            )
        if getattr(data, "dataset_type", "") != "pde_synthetic":
            return HealthCheckResult(
                passed=True,
                check_name="pde_synthetic_datasets",
                message="Not a pde_synthetic dataset; skipping.",
                severity="info",
            )
        has_index = data.source.index_path is not None
        datasets_list = getattr(data, "datasets", None) or []
        # The pde_synthetic dataset code (dataset_instantiator.py
        # _create_pde_synthetic_dataset) only consumes config.pde_problem,
        # config.num_synthetic_samples, and config.patch_size. The
        # datasets[].path field is unused — keeping it set causes the
        # manifest_loader to mistakenly require an H5 path. So pde_problem
        # alone is sufficient.
        has_pde_problem = bool(getattr(data, "pde_problem", None))
        if (
            has_index
            or has_pde_problem
            or (isinstance(datasets_list, list) and len(datasets_list) > 0)
        ):
            return HealthCheckResult(
                passed=True,
                check_name="pde_synthetic_datasets",
                message=("pde_synthetic has pde_problem, index_path, or datasets entry."),
                severity="info",
            )
        return HealthCheckResult(
            passed=False,
            check_name="pde_synthetic_datasets",
            message=(
                "dataset_type='pde_synthetic' but none of data.pde_problem, "
                "data.index_path, or data.datasets is provided."
            ),
            severity="error",
            category="data_loader",
            yaml_keys=["data.pde_problem", "data.index_path", "data.datasets"],
            fix_hint=("Set data.pde_problem (e.g. 'burgers_1d', 'darcy_2d')."),
        )

    # ------------------------------------------------------------------
    # Phase 8: Transforms + Physics contracts
    # ------------------------------------------------------------------

    def check_sfc_scan_mode_matches_spatial_dims(
        self, config: TrainingSettings
    ) -> HealthCheckResult:
        """Reject SFC scan_mode whose rank disagrees with data spatial_dims.

        ``model.model_kwargs.scan_mode`` is the linearizer the model
        uses to flatten the spatial grid into a 1-D Mamba sequence.
        ``hilbert_2d`` requires rank-2 input, ``hilbert_3d`` rank-3,
        ``raster_1d`` rank-1, etc. A mismatch causes the linearizer to
        crash at first batch with an unhelpful index error.
        """
        from spectramr.infrastructure.validation.spec_card import _derive_data_form

        data = getattr(config, "data", None)
        model = getattr(config, "model", None)
        if data is None or model is None:
            return HealthCheckResult(
                passed=True,
                check_name="sfc_scan_mode",
                message="data or model section absent; skipping.",
                severity="info",
            )
        mk = getattr(model, "model_kwargs", None) or {}
        if not isinstance(mk, dict):
            return HealthCheckResult(
                passed=True,
                check_name="sfc_scan_mode",
                message="model.model_kwargs not a dict; skipping.",
                severity="info",
            )
        scan_mode = mk.get("scan_mode")
        if not scan_mode:
            return HealthCheckResult(
                passed=True,
                check_name="sfc_scan_mode",
                message="No scan_mode declared; not an SFC-using model.",
                severity="info",
            )
        # The rank advertised by the scan_mode suffix.
        suffix_to_rank = {"_1d": 1, "_2d": 2, "_3d": 3}
        expected_rank = next(
            (r for s, r in suffix_to_rank.items() if scan_mode.endswith(s)),
            None,
        )
        if expected_rank is None:
            return HealthCheckResult(
                passed=True,
                check_name="sfc_scan_mode",
                message=f"scan_mode={scan_mode!r} has no _Nd suffix; skipping rank check.",
                severity="info",
            )
        # Rank from the model's spatial_shape kwarg (if declared) takes
        # precedence over data; fall back to data patch_size rank.
        spatial_shape = mk.get("spatial_shape")
        if spatial_shape and isinstance(spatial_shape, (list, tuple)):
            actual_rank = len(spatial_shape)
            source = "model.model_kwargs.spatial_shape"
        else:
            data_form = _derive_data_form(config)
            actual_rank = data_form.get("spatial_dims")
            source = "data.sampling.patch_size"
        if actual_rank is None:
            return HealthCheckResult(
                passed=True,
                check_name="sfc_scan_mode",
                message=f"Cannot infer spatial rank from {source}; skipping.",
                severity="info",
            )
        if actual_rank != expected_rank:
            return HealthCheckResult(
                passed=False,
                check_name="sfc_scan_mode",
                message=(
                    f"scan_mode={scan_mode!r} requires rank {expected_rank} "
                    f"but {source} declares rank {actual_rank}."
                ),
                severity="error",
                category="sfc_scan_mode",
                yaml_keys=["model.model_kwargs.scan_mode", source],
                fix_hint=(
                    f"Either set scan_mode to a rank-{actual_rank} variant "
                    f"(e.g. raster_{actual_rank}d, hilbert_{actual_rank}d) "
                    f"or change {source} to rank {expected_rank}."
                ),
            )
        return HealthCheckResult(
            passed=True,
            check_name="sfc_scan_mode",
            message=f"scan_mode={scan_mode!r} (rank {expected_rank}) matches {source} (rank {actual_rank}).",
            severity="info",
        )

    def check_slice_axis_matches_depth_layout(self, config: TrainingSettings) -> HealthCheckResult:
        """A NIfTI patch is depth-last, so every slice/gather adapter must fold its last axis.

        The NIfTI loaders take the last on-disk axis as depth (``data/nifti_export.py``),
        so a ``[H, W, D]`` patch is ``[B, C, H, W, D]`` in the model input. The slicer's
        ``axis`` is an index into that 5-D tensor (adapter default ``2``, which is ``H``).
        """
        check_name = "slice_axis_matches_depth_layout"
        data = getattr(config, "data", None)
        dataset_type = str(getattr(data, "dataset_type", "") or "")
        sampling = getattr(data, "sampling", None)
        patch = getattr(sampling, "patch_size", None)
        if not dataset_type.startswith("nifti") or patch is None or len(patch) != 3:
            return HealthCheckResult(True, check_name, "not a depth-last NIfTI 3-D patch", "info")
        adapters = getattr(config, "adapters", None)
        offenders: list[str] = []
        for hook in ("pre_model", "pre_loss_target", "post_model"):
            for step in getattr(adapters, hook, None) or []:
                name = getattr(step, "name", None)
                if name not in ("slice_3d_to_2d", "gather_2d_to_3d"):
                    continue
                axis = int(getattr(step, "axis", 2))
                resolved = axis if axis >= 0 else 5 + axis
                if resolved != 4:
                    offenders.append(f"{hook}.{name} axis={axis}")
        if offenders:
            return HealthCheckResult(
                False,
                check_name,
                (
                    f"{', '.join(offenders)} folds an in-plane axis of the depth-last "
                    f"NIfTI patch {list(patch)}: the 2-D slices come out "
                    f"{patch[0]}x{patch[2]} instead of {patch[0]}x{patch[1]}. "
                    f"Set axis: -1 (the depth axis) on every slice/gather step."
                ),
                "error",
                category="slice_axis_not_depth",
                yaml_keys=["adapters.pre_model", "adapters.pre_loss_target"],
            )
        return HealthCheckResult(True, check_name, "slice/gather axis folds the depth axis", "info")
