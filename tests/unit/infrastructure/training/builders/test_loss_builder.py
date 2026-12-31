"""Domain-bridge contract for ``LossBuilder._build_list_based_losses``.

Targets ``spectramr.infrastructure.training.builders.loss_builder``.

The regression under test is the **double Fourier bridge** (issue #467). With
``losses.output_domain: kspace`` the builder wraps every ``image_losses`` entry in
``DifferentiableFourierBridge`` (iFFT -> magnitude) and every ``complex_losses``
entry in the same bridge with ``return_complex=True``. Several losses
(``complex_spatial_gradient``, ``sense_adjoint_l1``, ``rician_consistency``,
``background_suppression``) already carry their OWN bridge, so declaring them
under a bridged list inverse-transformed the tensor twice:

  [B, 8, H, W] k-space -> ifft2c -> abs() -> [B, 4, H, W] real magnitude
                       -> re-paired as [B, 2, H, W] complex  (coil-0 magnitude
                          becomes the real part, coil-1 the imaginary part)
                       -> ifft2c AGAIN

Nothing raised, no shape error, no NaN, and the value stayed finite — so the whole
``kspace_filling`` cohort trained a ``complex_spatial_gradient`` term at weight 1.0
that never saw phase, and a ``sense_adjoint_l1`` fidelity term whose 4-coil
sensitivity maps were silently truncated to 2 to match the halved channel count.

These tests pin the rejection and the two accepted placements.
"""

from __future__ import annotations

import types
from types import SimpleNamespace

import pytest
import torch

from spectramr.config.schemas.loss import LossComponentConfig, LossConfigSchema
from spectramr.domain.exceptions import ConfigurationError
from spectramr.infrastructure.training.builders.loss_builder import LossBuilder

# Losses that bridge from k-space internally. Kept in sync with the guard, which
# detects them structurally via the ``use_fourier_bridge`` attribute rather than
# by name — so a new self-bridging loss is covered without touching this list.
SELF_BRIDGING = ("complex_spatial_gradient", "sense_adjoint_l1")


class _ConfigShim:
    """Minimal config surface ``_build_list_based_losses`` reads.

    Mirrors the shim ``infrastructure.domain_validation`` already uses, so the
    test exercises the real builder rather than a mock of it.
    """

    def __init__(self, losses: LossConfigSchema) -> None:
        self.losses = losses
        self.objectives = None
        self.training = SimpleNamespace(strategy_class=None, training_mode="reconstruction")
        self.training_mode = "reconstruction"
        self.deep_supervision_weight = 0.0


def _build(**lists: list[LossComponentConfig]) -> LossBuilder:
    losses = LossConfigSchema(policy={"output_domain": "kspace"}, **lists)
    builder = LossBuilder(_ConfigShim(losses), device="cpu")  # type: ignore[arg-type]
    builder._build_list_based_losses()
    return builder


def _entry(name: str, **kwargs: object) -> LossComponentConfig:
    return LossComponentConfig(name=name, weight=1.0, enabled=True, kwargs=kwargs)


@pytest.mark.parametrize("name", SELF_BRIDGING)
def test_self_bridging_loss_under_image_losses_is_rejected(name: str) -> None:
    """#467: the double bridge must fail loud, not produce a finite wrong number."""
    with pytest.raises(ConfigurationError) as exc:
        _build(image_losses=[_entry(name)])

    msg = str(exc.value)
    assert "inverse-transformed twice" in msg, msg
    # The message must name the fix, not just the symptom (pitfall #9).
    assert "losses.kspace_losses" in msg, msg
    assert "use_fourier_bridge" in msg, msg
    # It must NOT be buried under the generic "Failed to create <name> loss".
    assert not msg.startswith("Failed to create"), msg


@pytest.mark.parametrize("name", SELF_BRIDGING)
def test_self_bridging_loss_under_complex_losses_is_rejected(name: str) -> None:
    """``complex_losses`` bridges too (return_complex=True) — same double iFFT."""
    with pytest.raises(ConfigurationError, match="inverse-transformed twice"):
        _build(complex_losses=[_entry(name)])


@pytest.mark.parametrize("name", SELF_BRIDGING)
def test_self_bridging_loss_under_kspace_losses_is_unwrapped(name: str) -> None:
    """The correct placement: bridge mode 'none', so the loss's own iFFT is the only one."""
    builder = _build(kspace_losses=[_entry(name)])

    loss_fn = builder._losses[name]
    assert type(loss_fn).__name__ != "_BridgedLoss", (
        f"{name} under kspace_losses must be registered unwrapped; got {type(loss_fn).__name__}"
    )
    assert loss_fn.use_fourier_bridge is True


@pytest.mark.parametrize("name", SELF_BRIDGING)
def test_inner_bridge_can_be_disabled_to_keep_the_outer_one(name: str) -> None:
    """The documented escape hatch: one transform, applied by the outer bridge.

    Note the key is ``kwargs:``, not ``config:`` — ``LossComponentConfig`` is
    ``extra="ignore"``, so a ``config:`` block is silently dropped (issue #468).
    """
    builder = _build(image_losses=[_entry(name, use_fourier_bridge=False)])

    loss_fn = builder._losses[name]
    assert type(loss_fn).__name__ == "_BridgedLoss"
    assert loss_fn.bridge.spatial_loss_fn.use_fourier_bridge is False


def test_plain_image_loss_still_gets_the_bridge() -> None:
    """The guard must not disturb a genuine image-domain loss (no false positives)."""
    builder = _build(image_losses=[_entry("l1")])

    loss_fn = builder._losses["l1"]
    assert type(loss_fn).__name__ == "_BridgedLoss"
    assert loss_fn.bridge.return_complex is False


def test_plain_kspace_loss_is_unwrapped() -> None:
    builder = _build(kspace_losses=[_entry("complex_l1")])

    assert type(builder._losses["complex_l1"]).__name__ != "_BridgedLoss"


def test_bridge_matrix_docstring_matches_the_code() -> None:
    """The docstring's bridge matrix drifted from the code once already.

    It claimed ``output_domain=image`` FFT-bridges ``kspace_losses`` and that
    ``complex_image`` FFT-bridges them too; the code sets ``none`` for every list
    in both cases. A wrong matrix is worse than none — it is what makes a
    misplacement look deliberate on review.
    """
    doc = LossBuilder._build_list_based_losses.__doc__ or ""
    assert "FFT bridge (forward)" not in doc, (
        "stale bridge matrix: the code never inserts a forward-FFT bridge"
    )
    assert "inverse-transformed TWICE" in doc, "the self-bridge rule must be documented"


# ─────────────────────────────────────────────────────────────────────────────
# Schema-declared per-loss kwargs reach list-built losses (issue #467 follow-up)
#
# ``losses.reconstruction.log_spectral_skip_fft: true`` was honoured only by the
# LEGACY ``_build_all_dynamic`` path. A list-based arm read it, logged it as
# configured, and then built ``log_spectral`` with the constructor default
# ``skip_fft=False`` — so the loss applied a forward ``fft2c`` to an
# already-k-space tensor, making a log-SPECTRAL penalty into an image-domain
# log-magnitude one. 17 kspace_filling arms carried exactly that.
# ─────────────────────────────────────────────────────────────────────────────


def _build_with_recon(recon: dict, **lists: list[LossComponentConfig]) -> LossBuilder:
    losses = LossConfigSchema(policy={"output_domain": "kspace"}, reconstruction=recon, **lists)
    builder = LossBuilder(_ConfigShim(losses), device="cpu")  # type: ignore[arg-type]
    builder._build_list_based_losses()
    return builder


def test_schema_declared_kwargs_reach_list_built_losses() -> None:
    """The knob is declared on the loss schema, not on the list entry."""
    builder = _build_with_recon(
        {"log_spectral_skip_fft": True},
        kspace_losses=[LossComponentConfig(name="log_spectral", weight=0.1, enabled=True)],
    )

    assert builder._losses["log_spectral"].skip_fft is True, (
        "losses.reconstruction.log_spectral_skip_fft was dropped, so log_spectral "
        "would re-apply fft2c to an already-k-space tensor"
    )


def test_schema_kwargs_default_is_still_respected() -> None:
    """Not declaring it must leave the constructor default alone."""
    builder = _build_with_recon(
        {"log_spectral_skip_fft": False},
        kspace_losses=[LossComponentConfig(name="log_spectral", weight=0.1, enabled=True)],
    )

    assert builder._losses["log_spectral"].skip_fft is False


def test_per_entry_kwargs_win_over_the_schema() -> None:
    """A ``kwargs:`` on the list entry is an override, not a tie."""
    builder = _build_with_recon(
        {"log_spectral_skip_fft": True},
        kspace_losses=[
            LossComponentConfig(
                name="log_spectral", weight=0.1, enabled=True, kwargs={"skip_fft": False}
            )
        ],
    )

    assert builder._losses["log_spectral"].skip_fft is False


def test_schema_loss_kwargs_is_a_single_source_of_truth() -> None:
    """Both build paths must read the same map.

    The legacy path built its ``kwargs_map`` inline; duplicating that mapping for
    the list path would be two sources of truth for the same knob (the failure
    mode CLAUDE.md #13b describes for loss WEIGHTS).
    """
    import inspect

    src = inspect.getsource(LossBuilder._build_all_dynamic)
    assert "kwargs_map = self._schema_loss_kwargs()" in src, (
        "the legacy path must consume the shared SSOT, not rebuild the map inline"
    )
    assert 'kwargs_map["log_spectral"]' not in src, "inline map still present"


class TestPerEntryKwargsReachTheConstructor:
    """A kwarg that never reaches the constructor changes the objective silently.

    `sobolev_order: 1` was declared by 56 arms, dropped by `extra="ignore"`, and
    deleted as dump-identical -- because `SobolevKSpaceLoss` had no `order`
    parameter at all (#560, #615). Nothing in any artifact said so.

    Posture is RAISE, not drop-and-record, and that is a measured choice: across
    the loadable corpus 33 loss entries declare a non-empty `kwargs:` and all 33
    keys reach their constructor, and all 19 schema-derived `kwargs_map` entries
    do too. At zero violations the raise costs nothing today, and it puts losses
    beside `scheduler_resolution`, which raises on an unroutable knob.
    """

    def test_unknown_kwarg_raises_naming_the_loss_and_the_accepted_set(self):
        with pytest.raises(ConfigurationError) as exc:
            _build(
                kspace_losses=[
                    LossComponentConfig(
                        name="sobolev_kspace",
                        weight=1.0,
                        kwargs={"sobolev_order": 1},
                    )
                ]
            )
        msg = str(exc.value)
        assert "sobolev_kspace" in msg
        assert "sobolev_order" in msg
        assert "reduction" in msg, "the error must say what the ctor DOES accept"

    def test_valid_kwarg_reaches_the_constructor(self):
        builder = _build(
            kspace_losses=[
                LossComponentConfig(
                    name="sobolev_kspace", weight=1.0, kwargs={"reduction": "sum"}
                )
            ]
        )
        assert builder._losses["sobolev_kspace"].reduction == "sum"

    def test_focal_frequency_rejects_an_unknown_kwarg(self):
        """`focal_frequency` has an explicit signature, so a misspelled kwarg is refused."""
        with pytest.raises(ConfigurationError, match="anything_at_all"):
            _build(
                image_losses=[
                    LossComponentConfig(
                        name="focal_frequency", weight=1.0, kwargs={"anything_at_all": 1}
                    )
                ]
            )

    def test_entry_without_kwargs_is_unaffected(self):
        builder = _build(
            kspace_losses=[LossComponentConfig(name="sobolev_kspace", weight=1.0)]
        )
        assert "sobolev_kspace" in builder._losses


# ---------------------------------------------------------------------------
# #2338: every k-space -> image step on the loss path decompresses the arm's
# log1p-compressed k-space. The builder sets `log_scaled` from the data spec and
# refuses a self-bridging loss that cannot take it.
# ---------------------------------------------------------------------------


class _DataShim:
    def __init__(self, *, log_scaling: bool, enabled: bool = True) -> None:
        self.processing = type(
            "P",
            (),
            {
                "enable_kspace_normalization": enabled,
                "kspace_percentile": 0.95,
                "kspace_scale_domain": "image",
                "enable_log_scaling": log_scaling,
                "log_scaling_center_fraction": 0.25,
            },
        )()


def _build_with_data(data, **lists: list[LossComponentConfig]) -> dict:
    losses = LossConfigSchema(policy={"output_domain": "kspace"}, **lists)
    shim = _ConfigShim(losses)
    shim.data = data
    builder = LossBuilder(shim, device="cpu")  # type: ignore[arg-type]
    builder._build_list_based_losses()
    return builder.build()


_KSPACE_TO_IMAGE_STACK = {
    "kspace_losses": [_entry("complex_spatial_gradient"), _entry("sense_adjoint_l1")],
    "image_losses": [_entry("hfen")],
    "complex_losses": [_entry("coil_subspace_residual", input_domain="image")],
}


def _flags(built: dict) -> dict[str, list[bool]]:
    """``log_scaled`` of every module that actually moves k-space to the image.

    A loss behind the builder's bridge with ``input_domain: image`` carries the
    attribute but performs no transform, so it is not a step and is not listed.
    """
    from spectramr.models.losses.physics_losses import DifferentiableFourierBridge

    return {
        name: [
            m.log_scaled
            for m in loss.modules()
            if hasattr(m, "log_scaled")
            and (
                isinstance(m, DifferentiableFourierBridge)
                or getattr(m, "use_fourier_bridge", False) is True
            )
        ]
        for name, loss in built.items()
    }


def test_a_log_scaled_arm_flags_every_kspace_to_image_step() -> None:
    flags = _flags(_build_with_data(_DataShim(log_scaling=True), **_KSPACE_TO_IMAGE_STACK))
    assert set(flags) == {
        "complex_spatial_gradient",
        "sense_adjoint_l1",
        "hfen",
        "coil_subspace_residual",
    }
    for name, values in flags.items():
        assert values and all(values), (name, values)


@pytest.mark.parametrize(
    "data", [_DataShim(log_scaling=False), _DataShim(log_scaling=True, enabled=False), None]
)
def test_an_uncompressed_arm_leaves_every_step_unflagged(data) -> None:
    """No log scaling, normalisation off (log never applied), or no data block."""
    for name, values in _flags(_build_with_data(data, **_KSPACE_TO_IMAGE_STACK)).items():
        assert values and not any(values), (name, values)


def test_a_self_bridging_loss_without_the_flag_is_refused() -> None:
    """Planted: a loss that iFFTs by itself but cannot be told the plane is compressed."""
    import torch

    class _BlindBridge(torch.nn.Module):
        use_fourier_bridge = True

        def forward(self, pred, target):
            return (pred - target).abs().mean()

    losses = LossConfigSchema(
        policy={"output_domain": "kspace"}, kspace_losses=[_entry("complex_l1")]
    )
    shim = _ConfigShim(losses)
    shim.data = _DataShim(log_scaling=True)
    builder = LossBuilder(shim, device="cpu")  # type: ignore[arg-type]
    builder._build_list_based_losses()
    builder._losses["blind"] = _BlindBridge()
    with pytest.raises(ConfigurationError, match="log_scaled"):
        builder.build()


def test_a_loss_that_owns_a_bridge_child_is_covered_through_the_child() -> None:
    """ComplexGradientLoss has no flag of its own; its bridge child carries it."""
    built = _build_with_data(
        _DataShim(log_scaling=True), kspace_losses=[_entry("complex_spatial_gradient")]
    )
    loss = built["complex_spatial_gradient"]
    assert not hasattr(loss, "log_scaled")
    assert loss.bridge.log_scaled is True


def test_the_bridge_wrapper_table_covers_exactly_the_two_bridged_modes() -> None:
    """The mode -> (return_complex, label) table replaced an if/elif; 'none' stays native."""
    from spectramr.infrastructure.training.builders.loss_builder import _BRIDGE_WRAPPERS

    assert _BRIDGE_WRAPPERS == {
        "ifft_magnitude": (False, "iFFT→magnitude bridge"),
        "ifft_complex": (True, "iFFT→complex bridge"),
    }


@pytest.mark.parametrize(
    "first, second",
    [("kspace_losses", "image_losses"), ("image_losses", "complex_losses")],
)
def test_one_name_in_two_domain_lists_raises(first: str, second: str) -> None:
    """#2039: modules are keyed by bare name, so the later list used to overwrite the earlier."""
    with pytest.raises(ConfigurationError, match="declared in both"):
        _build(**{first: [_entry("l1")], second: [_entry("l1")]})


def test_a_disabled_duplicate_is_not_a_collision() -> None:
    builder = _build(
        kspace_losses=[LossComponentConfig(name="l1", weight=1.0, enabled=False)],
        image_losses=[_entry("l1")],
    )
    assert set(builder._losses) == {"l1"}


# ---------------------------------------------------------------------------
# Loss v4 (P1.3): `ring_rung_normalized_l1` scores linear k-space, so the
# builder refuses it on a log1p-compressed data path.
# ---------------------------------------------------------------------------

_RING_RUNG = LossComponentConfig(
    name="ring_rung_normalized_l1", weight=1.0, kwargs={"num_rungs": 35, "ema_decay": 0.99}
)


def test_a_linear_kspace_loss_on_a_log_scaled_arm_is_refused() -> None:
    """Planted: the normaliser would equalise log1p residuals, not k-space ones."""
    with pytest.raises(ConfigurationError, match="enable_log_scaling: false"):
        _build_with_data(_DataShim(log_scaling=True), kspace_losses=[_RING_RUNG])


@pytest.mark.parametrize(
    "data", [_DataShim(log_scaling=False), _DataShim(log_scaling=True, enabled=False)]
)
def test_a_linear_kspace_loss_on_a_linear_arm_builds(data) -> None:
    assert set(_build_with_data(data, kspace_losses=[_RING_RUNG])) == {"ring_rung_normalized_l1"}


def _loss_v4_settings(tmp_path):
    """The attention_none arm with SPEC 1 section 7's loss block and a linear data path."""
    from pathlib import Path

    import yaml

    from spectramr.config.settings import TrainingSettings

    cohort = Path(__file__).resolve().parents[5] / "experiments/inprogress/kspace_filling"
    arm = cohort / "attention_shootout/experiment_11_attention_none.yaml"
    raw = yaml.safe_load(arm.read_text())
    raw["data"]["processing"]["enable_log_scaling"] = False
    raw["model"]["model_kwargs"]["network_log_compress"] = True
    raw["losses"] = {
        "reconstruction": {
            "warmup_losses": [],
            "lambda_l1": 0.0,
            "lambda_complex_l1": 0.0,
            "lambda_pre_dc_kspace": 0.0,
            "lambda_pre_dc_acquired": 0.0,
            "lambda_perceptual": 0.0,
        },
        "physics": {
            "lambda_bloch_residual": 0.0,
            "lambda_physics_constraint": 0.0,
            "lambda_snr_preserving": 0.0,
        },
        "image_losses": [],
        "complex_losses": [],
        "kspace_losses": [
            {
                "name": "ring_rung_normalized_l1",
                "weight": 1.0,
                "enabled": True,
                "kwargs": {"num_rungs": 35, "ema_decay": 0.99},
            },
            {
                "name": "sense_adjoint_l1",
                "weight": 0.3,
                "enabled": True,
                "kwargs": {"normalize": True},
            },
        ],
        "policy": {"output_domain": "kspace"},
    }
    (tmp_path / "arm.yaml").write_text(yaml.safe_dump(raw))
    return TrainingSettings.from_yaml(str(tmp_path / "arm.yaml"))


def test_the_loss_v4_block_trains_exactly_its_two_terms(tmp_path) -> None:
    """No fallback `reconstruction` slot: the schema default lambda_l1=10 must not arm it."""
    import torch

    from spectramr.models.losses.computers.unified_diffusion_reconstruction import (
        UnifiedDiffusionLossComputer,
    )

    settings = _loss_v4_settings(tmp_path)
    losses = (
        LossBuilder(settings, "cpu")
        .build_reconstruction_losses()
        .build_adversarial_losses()
        .build_physics_losses()
        .build_regularization_losses()
        .validate()
        .build()
    )
    assert set(losses) == {"ring_rung_normalized_l1", "sense_adjoint_l1"}
    computer = UnifiedDiffusionLossComputer(config=settings, device=torch.device("cpu"))
    assert computer.reconstruction_loss_fn is None
    g = torch.Generator().manual_seed(0)
    shape = (2, 4, 16, 16)
    target = torch.view_as_real(torch.randn(shape, dtype=torch.complex64, generator=g))
    target = target.movedim(-1, 2).flatten(1, 2)
    out = computer.compute(
        pred=target + 0.1 * torch.randn(target.shape, generator=g),
        target=target,
        iteration=5000,
        timesteps=torch.tensor([3, 20]),
        losses_dict=dict(losses),
        smaps=torch.randn(shape, dtype=torch.complex64, generator=g),
        mask=torch.ones(2, 1, 16, 16),
        acquired=torch.ones(2, 1, 16, 16),
    )
    # The non-finite counter is a diagnostic the stack reports beside every term.
    terms = set(out.components) - {"loss_nonfinite_substitutions"}
    assert terms == {"ring_rung_normalized_l1", "sense_adjoint_l1"}


def test_an_unknown_kwarg_on_the_linear_kspace_loss_is_refused() -> None:
    """Planted: a misspelt knob must not be absorbed by the keyword-only constructor."""
    typo = LossComponentConfig(
        name="ring_rung_normalized_l1",
        weight=1.0,
        kwargs={"num_rungs": 35, "ema_decay": 0.99, "ema_decy": 0.9},
    )
    with pytest.raises(ConfigurationError, match="cannot consume"):
        _build_with_data(_DataShim(log_scaling=False), kspace_losses=[typo])


def test_the_witness_reads_num_rungs_off_the_audit_dump(tmp_path) -> None:
    """``spectramr audit`` hands the witness ``settings.model_dump``, not the raw YAML."""
    from spectramr.infrastructure.validation.witness.checks.loss_horizon_checks import (
        ring_rung_loss_matches_horizon,
    )
    from spectramr.infrastructure.validation.witness.subject import WitnessSubject

    settings = _loss_v4_settings(tmp_path)
    assert ring_rung_loss_matches_horizon(WitnessSubject.for_audit(None, settings)).passed
    short = settings.model_dump(mode="json")
    short["losses"]["kspace_losses"][0]["kwargs"]["num_rungs"] = 34
    verdict = ring_rung_loss_matches_horizon(WitnessSubject.for_ci(None, short))
    assert verdict.passed is False and "num_rungs=34" in verdict.message


@pytest.mark.parametrize(
    ("chain", "bridges_target"),
    [
        (["fft_image_to_kspace"], True),
        (["fft_image_to_kspace", "ifft_kspace_to_image", "magnitude_from_complex"], False),
    ],
    ids=["chain_lands_beside_the_prediction", "chain_lands_in_the_loss_domain"],
)
def test_the_bridge_images_a_target_the_chain_left_in_kspace(chain, bridges_target) -> None:
    """An image loss on a k-space model: a target the declared chain left in k-space is
    bridged with the prediction; one it already made an image is not bridged again."""
    from pathlib import Path

    from spectramr.config.schemas.adapters import AdaptersConfigSchema
    from spectramr.config.settings import TrainingSettings

    arm = (
        Path(__file__).resolve().parents[5]
        / "experiments/inprogress/ulf_physics/exp_ulf_03_physics_guided_diffusion.yaml"
    )
    config = TrainingSettings.from_yaml(str(arm))
    adapters = AdaptersConfigSchema(
        pre_model=[{"name": "fft_image_to_kspace"}],
        pre_loss_target=[{"name": name} for name in chain],
    )
    config = config.model_copy(update={"adapters": adapters})
    losses = LossBuilder(config, "cpu").build_reconstruction_losses().build()
    assert losses["l2"].bridge.bridge_target is bridges_target


@pytest.mark.parametrize(
    ("dataset_type", "model_type", "cohort", "refuses"),
    [
        ("m4raw", "kspace_cold_diffusion", "kspace_filling", True),
        ("fastmri", "kspace_cold_diffusion", None, False),
        ("m4raw", "unet", None, False),
    ],
)
def test_the_complex_l1_channel_refusal_is_armed_for_the_m4raw_kspace_cohort_only(
    dataset_type, model_type, cohort, refuses
) -> None:
    from types import SimpleNamespace

    from spectramr.models.losses.complex_losses import ComplexL1Loss

    losses = LossConfigSchema(
        policy={"output_domain": "kspace"},
        kspace_losses=[LossComponentConfig(name="complex_l1", weight=1.0)],
    )
    shim = _ConfigShim(losses)
    shim.data = SimpleNamespace(dataset_type=dataset_type)
    shim.model = SimpleNamespace(model_type=model_type)
    # Membership is the declared ``workflow.cohort``, not the dataset or the model type.
    shim.workflow = SimpleNamespace(cohort=cohort)
    builder = LossBuilder(shim, device="cpu")  # type: ignore[arg-type]
    builder._build_list_based_losses()
    builder._apply_cohort_refusals()
    built = [m for m in builder._losses["complex_l1"].modules() if isinstance(m, ComplexL1Loss)]
    assert built and all(m.refuse_channel_mismatch is refuses for m in built)


def _kwargs_map(**blocks: dict) -> dict:
    losses = LossConfigSchema(policy={"output_domain": "kspace"}, **blocks)
    return LossBuilder(_ConfigShim(losses), device="cpu")._schema_loss_kwargs()  # type: ignore[arg-type]


def test_schema_kwargs_take_the_weights_the_raw_fields_carried() -> None:
    """The weight-table read returns what the raw ``lambda_*`` read did, written or defaulted."""
    written = _kwargs_map(
        physics={"lambda_physics_constraint": 0.4}, evidential={"lambda_evidential": 0.2}
    )
    assert written["data_consistency"]["lambda_dc"] == 0.4
    assert written["evidential"]["coeff"] == 0.2
    unwritten = _kwargs_map(physics={}, evidential={})
    losses = LossConfigSchema(physics={}, evidential={})
    assert unwritten["data_consistency"]["lambda_dc"] == losses.physics.lambda_physics_constraint
    assert unwritten["evidential"]["coeff"] == losses.evidential.lambda_evidential


def test_a_list_entry_weight_does_not_become_a_module_scalar() -> None:
    """The stack applies a list weight once; ``coeff`` and ``lambda_dc`` keep the section's own value."""
    kwargs = _kwargs_map(
        physics={},
        evidential={},
        image_losses=[
            LossComponentConfig(name="evidential", weight=0.3),
            LossComponentConfig(name="physics_constraint", weight=0.3),
        ],
    )
    defaults = LossConfigSchema(physics={}, evidential={})
    assert kwargs["evidential"]["coeff"] == defaults.evidential.lambda_evidential
    assert kwargs["data_consistency"]["lambda_dc"] == defaults.physics.lambda_physics_constraint


def _gan_losses(entries: list[dict]) -> dict:
    from spectramr.config.schemas.loss import LossConfigSchema

    class _Shim:
        def __init__(self, losses) -> None:
            self.losses = losses
            self.training = types.SimpleNamespace(strategy_class=None, training_mode="gan")

    losses = LossConfigSchema(
        gan={"enable_adversarial": True, "lambda_adv": 1.0, "gan_loss_type": "hinge"},
        image_losses=entries,
        policy={"output_domain": "image"},
    )
    return LossBuilder(_Shim(losses), device="cpu").build_adversarial_losses().build()


def test_composite_shares_the_ssim_module_built_from_the_entry() -> None:
    built = _gan_losses([{"name": "ssim", "weight": 0.5, "kwargs": {"window_size": 7}}])
    composite = built["adversarial"]
    assert composite.ssim_loss.window_size == 7
    assert composite.ssim_loss is built["ssim"]


def test_composite_ssim_without_an_entry_kwarg_is_the_default_construction() -> None:
    from spectramr.models.losses.ssim_loss import SSIMLoss

    composite = _gan_losses([{"name": "ssim", "weight": 0.5}])["adversarial"]
    assert composite.ssim_loss.window_size == SSIMLoss().window_size
    x, t = torch.rand(1, 1, 32, 32), torch.rand(1, 1, 32, 32)
    assert torch.equal(composite.ssim_loss(x, t), SSIMLoss()(x, t))


def test_composite_lpips_shares_the_entry_only_when_it_sets_a_net(monkeypatch) -> None:
    import spectramr.models.losses.lpips_loss as lpips_mod
    from spectramr.infrastructure.training.builders import loss_builder
    from spectramr.models.losses import entry_kwargs

    class _StubLPIPS(torch.nn.Module):
        def __init__(self, net: str = "alex", **_: object) -> None:
            super().__init__()
            self.net = net

    monkeypatch.setattr(lpips_mod, "LPIPSLoss", _StubLPIPS)
    real_create = loss_builder.create_loss
    monkeypatch.setattr(
        loss_builder,
        "create_loss",
        lambda name, **kw: _StubLPIPS(**kw) if name == "lpips" else real_create(name, **kw),
    )
    monkeypatch.setattr(entry_kwargs, "reject_unroutable_kwargs", lambda *a, **k: None)
    with_net = _gan_losses([{"name": "lpips", "weight": 0.1, "kwargs": {"net": "squeeze"}}])
    assert with_net["adversarial"].lpips_loss is with_net["lpips"]
    assert with_net["adversarial"].lpips_loss.net == "squeeze"
    no_net = _gan_losses([{"name": "lpips", "weight": 0.1}])
    assert no_net["lpips"].net == "alex" and no_net["adversarial"].lpips_loss.net == "vgg"


def test_a_strategy_only_term_cannot_be_listed_in_a_config() -> None:
    LossBuilder._refuse_strategy_only("l1")
    with pytest.raises(ConfigurationError, match="strategy's own term"):
        LossBuilder._refuse_strategy_only("weighted_residual_mean")


def test_a_config_that_lists_a_strategy_only_term_does_not_build() -> None:
    with pytest.raises(ConfigurationError, match="strategy's own term"):
        _gan_losses([{"name": "weighted_mse", "weight": 1.0}])
