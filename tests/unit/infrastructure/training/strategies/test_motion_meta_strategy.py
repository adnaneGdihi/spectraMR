"""Regression pins for ConcreteMotionMetaTrainingStrategy.

F-kspace-real (smoke audit 2026-06-13): the svd-coil ``experiment_vf_hyper_mamba_
meta`` arm delivers a *k-space* target (``dataset_type: kspace`` + svd coil-
processing → 2-channel real-interleaved k-space). The strategy applies the
kinematic motion operator + the reconstruction loss + cached visuals in image
domain, so the target MUST be IFFT'd to image domain first. The pre-fix code
asserted "target_complex is already an image" and dropped the IFFT — false for
k-space data: the REAL reference then rendered as raw |k-space| and the FAKE
collapsed to black.

Instantiating the strategy needs a full TrainingEnvironment + a CUDA NUFFT
kinematic operator, so the contract is pinned via source-text assertions plus a
behavioural check of the inherited ``_ensure_image_domain_target`` seam on CPU.
"""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import pytest
import torch

from spectramr.infrastructure.training.strategies import listed_loss_build as _build
from spectramr.infrastructure.training.loop_state import LoopState
from spectramr.infrastructure.training.strategies.motion_meta_strategy import (
    ConcreteMotionMetaTrainingStrategy,
)
from spectramr.config.schemas.training.motion import MotionConfig
from tests.utils.weight_table_stub import weight_table

# Anchored to this file, not to the CWD. A bare ``pathlib.Path("src/...")``
# resolves against the process working directory, and this read happens at
# MODULE level -- so launching pytest from anywhere but the repo root raises
# FileNotFoundError during collection, and a collection error is not a test
# failure: pytest discards the whole session. Running from ``tests/`` was
# measured to abort the run with "Interrupted: 2 errors during collection",
# taking every unrelated test with it.
_SRC_PATH = (
    pathlib.Path(__file__).resolve().parents[5]
    / "src/spectramr/infrastructure/training/strategies/motion_meta_strategy.py"
)
_SRC = _SRC_PATH.read_text(encoding="utf-8")

@pytest.fixture(autouse=True)
def _run_plan(monkeypatch):
    from spectramr.core import seeding

    monkeypatch.setattr(seeding, "_ACTIVE", seeding.SeedPlan(master=0))


def test_stale_already_an_image_claim_is_gone() -> None:
    """The misleading comment that justified dropping the IFFT must not return."""
    assert "target_complex is already an\n        # an image" not in _SRC
    assert "already\n        # an image" not in _SRC
    # The specific false justification string must be absent.
    assert "the prior ifft2c(fft2c(.)) was an identity round-trip" not in _SRC


def test_conversion_precedes_kinematic_op() -> None:
    """In the training path the conversion happens before the corruption."""
    conv = _SRC.index("self._ensure_image_domain_target(target_complex)")
    kin = _SRC.index("moved = self.kinematic_op(")
    assert conv < kin, "must convert the target to image domain BEFORE corrupting it"


def test_inherited_seam_iffts_svd_kspace_target() -> None:
    """Behavioural check of the inherited helper under a svd/kspace config."""
    s = ConcreteMotionMetaTrainingStrategy.__new__(ConcreteMotionMetaTrainingStrategy)
    s.loop_state = LoopState()
    s.config = SimpleNamespace(
        model=SimpleNamespace(model_type="hyper_mamba_unet", target_domain="image"),
        data=SimpleNamespace(
            dataset_type="kspace",
            normalize_kspace=False,
            output_domain="image",
            coil_processing_mode="svd",
        ),
        physics=SimpleNamespace(kspace=SimpleNamespace(enable_kspace_recon=False)),
    )
    from spectramr.infrastructure.physics.fft_ops import ifft2c

    kspace = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    out = s._ensure_image_domain_target(kspace)
    assert torch.allclose(out, ifft2c(kspace), atol=1e-6)


# ---------------------------------------------------------------------------
# Loss-weight SSOT (issue #1918 comment: "go through the losses, strategies,
# mixins and update them to the new paradigm").
#
# ``_setup_strategy_specific_components`` used to read
# ``self.config.losses.reconstruction.lambda_{l1,ssim,hfen}`` directly. That
# surface is the *category* paradigm; an arm on the *domain* paradigm declares
# ``losses.image_losses: [{name: l1, weight: ...}]`` and no ``reconstruction:``
# block at all -- but the schema still hands back a fully-defaulted
# ``ReconstructionLossesConfig``, so the raw read returned SCHEMA DEFAULTS and
# silently ignored the arm.
#
# The plant below is what gives these tests power: the one live arm
# (``experiment_vf_hyper_mamba_meta_v2``) declares l1 at exactly 10.0, which is
# also ``lambda_l1``'s default, so a config built from the arm agrees on both
# surfaces and cannot discriminate. The config here declares 3.7/0.25/0.5 --
# values no default can produce -- so a regression to the raw read reads
# 10.0/0.0/0.0 and fails loudly.
# ---------------------------------------------------------------------------


def _disagreeing_losses_config():
    """A domain-paradigm losses block whose weights differ from every default."""
    from spectramr.config.schemas.loss import LossComponentConfig, LossConfigSchema

    return LossConfigSchema(
        policy={"output_domain": "image"},
        image_losses=[
            LossComponentConfig(name="l1", weight=3.7, enabled=True),
            LossComponentConfig(name="ssim", weight=0.25, enabled=True),
            LossComponentConfig(name="hfen", weight=0.5, enabled=True),
        ],
    )


def test_the_two_surfaces_actually_disagree() -> None:
    """Guard the guard: if these ever agree, the test below is vacuous.

    A domain-only arm gets a defaulted category block back, so the raw read
    yields lambda_l1's default 1.0 and 0.0 for the two terms that have no
    default -- never the 3.7/0.25/0.5 the arm declared.
    """
    losses = _disagreeing_losses_config()
    assert losses.reconstruction is not None, "schema stopped defaulting the block"
    raw = (
        losses.reconstruction.lambda_l1,
        losses.reconstruction.lambda_ssim,
        losses.reconstruction.lambda_hfen,
    )
    assert raw == (1.0, 0.0, 0.0), f"defaults moved: {raw}"


def test_setup_resolves_weights_through_the_loss_weight_ssot(monkeypatch) -> None:
    """The strategy must apply the arm's DECLARED weights, not category defaults."""
    import spectramr.infrastructure.training.strategies.motion_meta_strategy as mod

    identity, kkw = torch.nn.Identity(), {}
    monkeypatch.setattr(mod, "KinematicForwardOperator", lambda **kw: kkw.update(kw) or identity)
    monkeypatch.setattr(mod, "VirtualFiducial", lambda **kw: identity)
    monkeypatch.setattr(_build, "create_loss", lambda name, **kw: identity)

    s = ConcreteMotionMetaTrainingStrategy.__new__(ConcreteMotionMetaTrainingStrategy)
    s.loop_state = LoopState()
    # Only ``config.losses`` participates in the assertion and it is a REAL
    # schema object; the rest is inert scaffolding the method happens to touch.
    s.device = torch.device("cpu")
    s.config = SimpleNamespace(
        data=SimpleNamespace(sampling=SimpleNamespace(patch_size=[32, 32]), nufft_backend="native"),
        training=SimpleNamespace(motion=MotionConfig()),
        losses=_disagreeing_losses_config(),
    )

    s._setup_strategy_specific_components()
    assert kkw["nufft_backend"] == "native"  # data.nufft_backend reaches the operator

    assert (s._lambda_l1, s._lambda_ssim, s._lambda_hfen) == (3.7, 0.25, 0.5), (
        "weights must come from the loss-weight SSOT (declared_loss_weights); "
        f"got {(s._lambda_l1, s._lambda_ssim, s._lambda_hfen)} -- (10.0, 0.0, 0.0) "
        "means the raw losses.reconstruction.lambda_* read is back"
    )


def test_undeclared_term_is_zero_not_a_default() -> None:
    """An arm that declares none of the three gets 0.0, never lambda_l1's 10.0."""
    import spectramr.infrastructure.training.strategies.motion_meta_strategy as mod
    from spectramr.config.schemas.loss import LossComponentConfig, LossConfigSchema

    identity = torch.nn.Identity()
    losses = LossConfigSchema(
        policy={"output_domain": "image"},
        image_losses=[LossComponentConfig(name="l2", weight=1.0, enabled=True)],
    )
    s = ConcreteMotionMetaTrainingStrategy.__new__(ConcreteMotionMetaTrainingStrategy)
    s.loop_state = LoopState()
    s.device = torch.device("cpu")
    s.config = SimpleNamespace(
        data=SimpleNamespace(sampling=SimpleNamespace(patch_size=[32, 32]), nufft_backend="native"),
        training=SimpleNamespace(motion=MotionConfig()),
        losses=losses,
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mod, "KinematicForwardOperator", lambda **kw: identity)
        mp.setattr(mod, "VirtualFiducial", lambda **kw: identity)
        mp.setattr(_build, "create_loss", lambda name, **kw: identity)
        s._setup_strategy_specific_components()

    assert (s._lambda_l1, s._lambda_ssim, s._lambda_hfen) == (0.0, 0.0, 0.0)


def test_raw_category_lambda_read_is_gone_from_source() -> None:
    """Belt-and-braces name pin, so a partial revert is visible in review."""
    assert "self.config.losses.reconstruction" not in _SRC
    assert "declared_loss_weights(self.config)" in _SRC


# ---------------------------------------------------------------------------
# Single-task control (training.motion.fixed_trajectory_seed): the meta arm draws
# a fresh trajectory per training batch, the control reuses one seeded trajectory,
# and both validate on random motion. Driven from the real arm YAMLs through the
# strategy factory.
# ---------------------------------------------------------------------------

_VF = pathlib.Path(__file__).resolve().parents[5] / "experiments/inprogress/vf"


def _strategy_from_arm(name: str) -> ConcreteMotionMetaTrainingStrategy:
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.physics.kinematic_forward import KinematicForwardOperator
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    config = TrainingSettings.from_yaml(str(_VF / f"{name}.yaml"))
    cls = TrainingStrategyFactory().get_strategy_class(config)
    assert cls is ConcreteMotionMetaTrainingStrategy
    s = cls.__new__(cls)
    s.loop_state = LoopState()
    s.config = config
    s.device = torch.device("cpu")
    s.kinematic_op = KinematicForwardOperator(im_size=(16, 16))
    s._setup_motion()
    return s


def _losses_with_theta_spy(s: ConcreteMotionMetaTrainingStrategy, validation: bool) -> torch.Tensor:
    from spectramr.infrastructure.physics.virtual_fiducial import VirtualFiducial

    seen: list[torch.Tensor] = []
    op = s.kinematic_op

    def spy(image: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
        seen.append(theta)
        return op(image, theta)

    s.kinematic_op = spy  # type: ignore[assignment]
    s.kinematic_op.generate_random_motion = op.generate_random_motion  # type: ignore[attr-defined]
    s.fiducial = VirtualFiducial(im_size=(16, 16), grid_spacing=4, sigma=1.0, learnable=False)
    s.env = SimpleNamespace(generator=lambda x, **kw: x)  # identity backbone
    identity_loss = torch.nn.L1Loss()
    s.loss_l1 = s.loss_ssim = s.loss_hfen = identity_loss
    s._lambda_l1, s._lambda_ssim, s._lambda_hfen = 1.0, 0.0, 0.0
    s._declared_weights = {"l1": 1.0}
    s._loss_weight_table = weight_table(s._declared_weights)
    target = torch.randn(2, 2, 16, 16)
    given = {"reconstruction": s._reconstruct(target, validation=True)} if validation else {}
    out = s._compute_losses_impl(target, target, epoch=0, **given)
    assert torch.isfinite(out["g_total_loss"])
    s.kinematic_op = op
    return seen[0]


def test_single_task_control_reuses_one_trajectory_in_training() -> None:
    s = _strategy_from_arm("experiment_vf_hyper_mamba_single_task_v2")
    assert s._fixed_theta is not None
    a = _losses_with_theta_spy(s, validation=False)
    b = _losses_with_theta_spy(s, validation=False)
    assert torch.equal(a, b), "the single-task control must train on one fixed trajectory"
    assert torch.equal(a[0], a[1]), "every sample in the batch shares the trajectory"


def test_validation_scores_the_loss_pass(monkeypatch: pytest.MonkeyPatch) -> None:
    """One operator call and one network run per batch, scored against the image-domain target."""
    import contextlib

    from spectramr.infrastructure.physics.fft_ops import ifft2c

    s = _strategy_from_arm("experiment_vf_hyper_mamba_meta_v2")
    _losses_with_theta_spy(s, validation=True)  # wires the losses and the identity backbone
    images: list[torch.Tensor] = []
    op = s.kinematic_op

    class _Spy:
        generate_random_motion = staticmethod(op.generate_random_motion)

        def __call__(self, image: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
            images.append(image)
            return op(image, theta)

    preds: list[torch.Tensor] = []

    def network(x: torch.Tensor, **kw: torch.Tensor) -> torch.Tensor:
        preds.append(2.0 * x)
        return preds[-1]

    for name, value in {
        "kinematic_op": _Spy(),
        "env": SimpleNamespace(generator=network),
        "snapshot_source": lambda *_: contextlib.nullcontext(),
        "_capture_model_output": lambda **_: contextlib.nullcontext(),
        "_ensure_image_domain_target": ifft2c,
    }.items():
        monkeypatch.setattr(s, name, value, raising=False)
    monkeypatch.setattr(type(s), "validation_metrics_computer", None)
    k = torch.randn(2, 1, 16, 16, dtype=torch.complex64)
    out = s.validation_step(k, k)
    assert len(images) == len(preds) == 1
    assert torch.equal(images[0], torch.cat([ifft2c(k), s.fiducial(batch_size=2)], dim=1))
    target = torch.cat([ifft2c(k).real, ifft2c(k).imag], dim=1)
    mse = (preds[0] - target).pow(2).flatten(1).mean(dim=1)
    assert out["val_psnr"] == pytest.approx(float((-10 * torch.log10(mse)).mean()), abs=1e-4)

    seen: list[dict] = []

    def compute(pred, _target, **kwargs):
        seen.append(kwargs)
        if len(seen) == 2:
            raise RuntimeError("metric broke")
        return {"psnr": pred.mean()}

    monkeypatch.setattr(type(s), "validation_metrics_computer", SimpleNamespace(compute=compute))
    assert "psnr" in s.validation_step(k, k)
    assert any(isinstance(v, (tuple, list)) for v in seen[0].values()), "phase metrics lost the pair"
    with pytest.raises(RuntimeError, match="metric broke"):
        s.validation_step(k, k)


def test_single_task_control_validates_on_random_motion() -> None:
    s = _strategy_from_arm("experiment_vf_hyper_mamba_single_task_v2")
    v = _losses_with_theta_spy(s, validation=True)
    assert not torch.equal(v, s._fixed_theta.expand_as(v))


def test_meta_arm_draws_a_new_trajectory_per_batch() -> None:
    s = _strategy_from_arm("experiment_vf_hyper_mamba_meta_v2")
    assert s._fixed_theta is None
    a = _losses_with_theta_spy(s, validation=False)
    b = _losses_with_theta_spy(s, validation=False)
    assert not torch.equal(a, b)


def test_pair_differs_only_in_the_seed() -> None:
    meta = _strategy_from_arm("experiment_vf_hyper_mamba_meta_v2").config.training.motion
    ctrl = _strategy_from_arm("experiment_vf_hyper_mamba_single_task_v2").config.training.motion
    assert meta.model_dump(exclude={"fixed_trajectory_seed"}) == ctrl.model_dump(
        exclude={"fixed_trajectory_seed"}
    )
    assert meta.fixed_trajectory_seed is None and ctrl.fixed_trajectory_seed is not None


def test_the_loss_converts_a_kspace_loader_target_itself() -> None:
    def cfg(mode):
        return SimpleNamespace(
            data=SimpleNamespace(
                dataset_type="kspace",
                processing=SimpleNamespace(enable_kspace_normalization=False),
                coils=SimpleNamespace(processing_mode=mode),
            )
        )

    assert ConcreteMotionMetaTrainingStrategy.converts_loader_target(cfg("svd"))
    assert not ConcreteMotionMetaTrainingStrategy.converts_loader_target(cfg("rss_image"))


def test_a_declared_image_loss_folds_onto_the_prediction() -> None:
    """Every declared image loss beyond l1/ssim/hfen trains at its weight on (pred, target)."""

    class _Gen(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(2, 2, 1)

        def forward(self, x: torch.Tensor, corrupted_fiducial: torch.Tensor) -> torch.Tensor:
            return self.conv(x)

    torch.manual_seed(0)
    gen = _Gen()
    target = torch.randn(2, 2, 8, 8)
    totals = []
    for losses in ({}, {"lpips": lambda p, t: (p - t).pow(2).mean() + 0.25}):
        s = ConcreteMotionMetaTrainingStrategy.__new__(ConcreteMotionMetaTrainingStrategy)
        s.loop_state = LoopState()
        s.env = SimpleNamespace(generator=gen, losses=losses)
        s.device = torch.device("cpu")
        s._training_motion = lambda b, validation: torch.zeros(b, 3)
        s._ensure_image_domain_target = lambda t: t
        s.kinematic_op = lambda image, theta: image.to(torch.complex64)
        s.fiducial = lambda batch_size: torch.ones(batch_size, 1, 8, 8)
        s.loss_l1 = s.loss_ssim = s.loss_hfen = lambda p, t: (p - t).abs().mean()
        s._lambda_l1, s._lambda_ssim, s._lambda_hfen = 10.0, 0.0, 0.0
        s._declared_weights = {"l1": 10.0, "lpips": 0.3}
        s._loss_weight_table = weight_table(s._declared_weights)
        totals.append(s._compute_losses_impl(target, target, epoch=0))
    delta = float(totals[1]["g_total_loss"]) - float(totals[0]["g_total_loss"])
    assert delta == pytest.approx(0.3 * float(totals[1]["loss_lpips"]), rel=1e-5)
    assert float(totals[0]["g_total_loss"]) == pytest.approx(10.0 * float(totals[0]["loss_l1"]))


def test_the_hyper_mamba_pair_serves_its_grid_on_motion_only() -> None:
    from spectramr.infrastructure.training.utils.held_out_severity import held_out_blocker

    for arm in ("experiment_vf_hyper_mamba_meta_v2", "experiment_vf_hyper_mamba_single_task_v2"):
        s = _strategy_from_arm(arm)
        assert held_out_blocker(type(s), s.config) is None
        assert s.held_out_axes() == ("motion",)


def test_setup_motion_refuses_a_missing_block_and_reads_a_declared_one() -> None:
    s = ConcreteMotionMetaTrainingStrategy.__new__(ConcreteMotionMetaTrainingStrategy)
    s.config = SimpleNamespace(training=SimpleNamespace(motion=None))
    with pytest.raises(ValueError, match=r"training\.motion"):
        s._setup_motion()
    s.config = SimpleNamespace(training=SimpleNamespace(motion=MotionConfig(max_translation=2.0)))
    s._setup_motion()
    assert s._max_translation == 2.0


def test_no_motion_gives_the_network_the_target() -> None:
    s = _strategy_from_arm("experiment_vf_hyper_mamba_meta_v2")
    _losses_with_theta_spy(s, validation=False)  # wires an identity backbone and L1
    s._max_translation = s._max_rotation = 0.0
    target = torch.randn(2, 2, 16, 16)
    assert float(s._compute_losses_impl(target, target, epoch=0)["loss_l1"]) < 1e-3
