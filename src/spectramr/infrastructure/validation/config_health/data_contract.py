"""Dangerous data, patch size, split leakage."""

from spectramr.config.settings import TrainingSettings
from spectramr.infrastructure.validation.config_health.results import HealthCheckResult


class DataContractHealthChecks:
    """Dangerous data, patch size, split leakage."""

    @staticmethod
    def _data_is_dangerous(config: TrainingSettings) -> str | None:
        """Return a danger label if the data is 3D / complex / multi-coil, else None.

        "Dangerous" = the data shape classes where an *undeclared* model contract
        most often crashes mid-training (the 3D-into-2D conv, the complex/k-space
        channel-layout confusion). Reuses ``spec_card._derive_data_form`` so the
        derivation (incl. the coil-combine→image collapse) matches the rest of the
        ladder exactly.
        """
        from spectramr.infrastructure.validation.spec_card import _derive_data_form

        df = _derive_data_form(config)
        if df.get("spatial_dims") == 3:
            return "3D"
        if df.get("domain_inferred") in ("kspace", "complex_image"):
            return "complex/k-space"
        return None

    def check_dangerous_data_requires_contract(self, config: TrainingSettings) -> HealthCheckResult:
        """Default-deny: an undeclared model on dangerous data is flagged.

        Layer-1(b) of the dimension-contract plan. Fires only on the genuinely
        dangerous quadrant (undeclared contract AND 3D/complex/multi-coil data),
        which is where the fail-soft skip turns into a runtime crash. Emitted at
        ``info`` during the rollout (the smoke wrapper is ``--strict``, so a
        warning would gate prematurely); promotion to ``error`` is the final,
        corpus-validated step. See ``docs/dimension_contract.rst``.
        """
        model = getattr(config, "model", None)
        model_type = getattr(model, "model_type", None) if model else None
        if not model_type:
            return HealthCheckResult(
                passed=True,
                check_name="dangerous_data_requires_contract",
                message="No model.model_type to inspect.",
                severity="info",
            )
        from spectramr.models.registry import MODEL_REGISTRY, get_model_capabilities

        if model_type not in MODEL_REGISTRY:
            return HealthCheckResult(
                passed=True,
                check_name="dangerous_data_requires_contract",
                message=f"Model {model_type!r} not in registry; skipped.",
                severity="info",
            )
        from spectramr.models.capabilities import CONTRACT_FIELDS

        # Ask for a DIMENSION CONTRACT specifically, not merely "any declared
        # capability field". This used to read
        # ``get_model_capabilities(model_type) is not None``, which was a proxy
        # -- correct only while ModelCapabilities held nothing but contract
        # fields, and already at odds with this branch's own message. #1916
        # moved the two conditioning flags onto the dataclass, and under the
        # old proxy the 9 models that declare a conditioning flag and no
        # dimension contract would have silently dropped out of this
        # default-deny bucket. Same constant as ``model_contract_declared``
        # (non-negotiable 17).
        declared = get_model_capabilities(model_type)
        if declared is not None and any(
            getattr(declared, f, None) is not None for f in CONTRACT_FIELDS
        ):
            return HealthCheckResult(
                passed=True,
                check_name="dangerous_data_requires_contract",
                message=f"Model {model_type!r} declares a dimension contract.",
                severity="info",
            )
        danger = self._data_is_dangerous(config)
        if danger is None:
            return HealthCheckResult(
                passed=True,
                check_name="dangerous_data_requires_contract",
                message="Data is trivial (2D real image); undeclared model allowed.",
                severity="info",
            )
        return HealthCheckResult(
            passed=True,  # info during rollout; becomes error after corpus validation
            check_name="dangerous_data_requires_contract",
            message=(
                f"Model {model_type!r} declares no dimension contract "
                f"(ModelCapabilities all-None) but data is {danger}. Once the "
                "rollout promotes this check it will be a hard error — an "
                "unaudited model must not run a 3D/complex/multi-coil arm."
            ),
            severity="info",
            category="dimension_contract",
            yaml_keys=[
                "model.model_type",
                "data.sampling.patch_size",
                "data.dataset_type",
                "data.coil_processing_mode",
            ],
            fix_hint=(
                "Back-fill spatial_dims (+ input_domain/output_domain) on this "
                "model's @register_model decorator."
            ),
        )

    def check_patch_size_power_of_two(self, config: TrainingSettings) -> HealthCheckResult:
        """Reject patch_size not divisible by ``2 ** len(channel_mult)`` for U-Net-like models."""
        data = getattr(config, "data", None)
        model = getattr(config, "model", None)
        if data is None or model is None:
            return HealthCheckResult(
                passed=True,
                check_name="patch_size_power_of_two",
                message="No data or model section.",
                severity="info",
            )
        kwargs = getattr(model, "model_kwargs", None) or {}
        if not isinstance(kwargs, dict):
            return HealthCheckResult(
                passed=True,
                check_name="patch_size_power_of_two",
                message="model_kwargs is not a dict.",
                severity="info",
            )
        channel_mult = kwargs.get("channel_mult") or kwargs.get("features")
        if not isinstance(channel_mult, (list, tuple)):
            return HealthCheckResult(
                passed=True,
                check_name="patch_size_power_of_two",
                message="No channel_mult / features list to derive downsampling depth.",
                severity="info",
            )
        downsample = 2 ** max(len(channel_mult) - 1, 0)
        patch_size = data.sampling.patch_size
        if patch_size is None:
            return HealthCheckResult(
                passed=True,
                check_name="patch_size_power_of_two",
                message="No patch_size declared.",
                severity="info",
            )
        # patch_size is typically [H, W] or [H, W, D].
        spatial_dims = list(patch_size)[:2]
        bad_dims = [d for d in spatial_dims if int(d) % downsample != 0]
        if bad_dims:
            return HealthCheckResult(
                passed=False,
                check_name="patch_size_power_of_two",
                message=(
                    f"patch_size {spatial_dims} not divisible by downsample factor "
                    f"{downsample} (= 2 ** {len(channel_mult) - 1} levels). "
                    "U-Net forward pass will fail at the bottleneck."
                ),
                severity="error",
                category="shape_mismatch",
                yaml_keys=[
                    "data.sampling.patch_size",
                    "model.model_kwargs.channel_mult",
                ],
                fix_hint=(
                    f"Use a patch_size where every spatial dim is a multiple of "
                    f"{downsample} (e.g. {downsample * 4} or {downsample * 8})."
                ),
            )
        return HealthCheckResult(
            passed=True,
            check_name="patch_size_power_of_two",
            message=(f"patch_size {spatial_dims} divisible by downsample factor {downsample}."),
            severity="info",
        )

    def check_train_val_split_leakage(self, config: TrainingSettings) -> HealthCheckResult:
        """Reject a config whose train and validation splits share subjects/files.

        Anchor: data-leak prevention, 2026-07-07. Delegates the record scan to
        the data-layer ``analyze_split_leakage`` (SSOT: file→records stays under
        ``src/spectramr/data/``). Supports every split strategy — two manifests
        (compare directly) and every split the crate draws, replayed through
        ``ManifestLoader.load_index`` with the run's partition seed. A loader or crate refusal
        is an error carrying its reason; only an inapplicable audit (no data section, a route
        with no manifest pool, data absent from this host) is an info skip that says why.
        """
        from spectramr.core.seeding import SeedPlan
        from spectramr.data.splits.split_leakage import analyze_split_leakage
        from spectramr.data.splits.split_leakage_core import SplitStatus

        plan = SeedPlan.for_data(config)
        dataset_type = config.data.dataset_type
        rep = analyze_split_leakage(
            config,
            split_seed=plan.partition_seed(dataset_type),
            few_shot_seed=plan.few_shot_seed(dataset_type),
        )
        if rep.status == SplitStatus.LEAK:
            sample = ", ".join(rep.overlap[:8])
            return HealthCheckResult(
                passed=False,
                check_name="train_val_split_leakage",
                message=(
                    f"DATA LEAK ({rep.mode}, {rep.key_kind}-level): {rep.detail} "
                    f"train={rep.n_train} val={rep.n_val}. Overlap: {sample}"
                ),
                severity="error",
                category="data_leakage",
                yaml_keys=[
                    "data.index_path",
                    "data.validation_index_path",
                    "data.split.type",
                ],
                fix_hint=(
                    "Rebuild the split so no subject/file is in both train and "
                    "val: regenerate the manifests with "
                    "`python tools/manifest/regenerate_manifests.py`, or give every "
                    "record a subject_id so the crate groups a subject's records."
                ),
            )
        if rep.status == SplitStatus.REFUSED:
            return HealthCheckResult(
                passed=False,
                check_name="train_val_split_leakage",
                message=f"DATA LOADER REFUSES ({rep.mode}): {rep.detail}",
                severity="error",
                category="data_leakage",
                yaml_keys=["data.index_path", "data.validation_index_path"],
            )
        if rep.status == SplitStatus.SKIPPED:
            return HealthCheckResult(
                passed=True,
                check_name="train_val_split_leakage",
                message=f"split-leakage check skipped ({rep.mode}): {rep.detail}",
                severity="info",
            )
        return HealthCheckResult(
            passed=True,
            check_name="train_val_split_leakage",
            message=(
                f"no train/val leakage ({rep.mode}): {rep.detail} "
                f"train={rep.n_train} val={rep.n_val}."
            ),
            severity="info",
        )
