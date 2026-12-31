"""Regression pins for ConcreteDistillationStrategy (smoke audit 2026-06-03).

F7a — ``validation_step`` used to call ``_compute_losses_impl(target, target)``
(target compared to itself), so it returned only loss scalars and never an
actual reconstruction metric. Early stopping monitors ``val_robust_mri_psnr``,
which was therefore never emitted ("Early Stopping monitor metric ... not found
in validation metrics", smoke run 20260603_182243). It now runs the blind
student forward on a corrupted target and computes ``val_``-prefixed metrics via
the SSOT validation-metrics computer.

F7b — ``_load_teacher`` logged a WARNING when no teacher checkpoint was
configured, even though no-teacher is a supported, graceful mode (the
distillation loss simply becomes 0.0). A WARNING here trips the smoke audit
(CLAUDE.md #10) on every distillation arm run without a Method-A checkpoint, so
it is now INFO.

These are grep-pins (source-text assertions) — instantiating the strategy needs
a full TrainingEnvironment + generator + simulator, which is out of scope for a
unit test. The behavioural contract is pinned so a future refactor cannot
silently regress it.
"""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import pytest
import torch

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
    / "src/spectramr/infrastructure/training/strategies/distillation_strategy.py"
)
_SRC = _SRC_PATH.read_text(encoding="utf-8")


def _validation_step_body() -> str:
    """Return the source of ``validation_step`` (up to the next method or EOF)."""
    start = _SRC.index("def validation_step(")
    rest = _SRC[start + 1 :]
    nxt = rest.find("\n    def ")  # validation_step may be the last method
    end = len(rest) if nxt == -1 else nxt
    return _SRC[start : start + 1 + end]


def test_validation_step_does_not_compare_target_to_itself() -> None:
    body = _validation_step_body()
    assert "_compute_losses_impl(target, target" not in body, (
        "validation_step must not grade the target against itself — that "
        "returns losses, never val_robust_mri_psnr (smoke audit 2026-06-03, F7a)"
    )


def test_validation_step_emits_val_metrics_from_forward_pass() -> None:
    body = _validation_step_body()
    # Runs the student forward and routes through the SSOT metrics computer,
    # returning val_-prefixed metrics so early stopping resolves its monitor.
    assert "_get_validation_metrics_computer" in body
    assert "self.generator_model" in body
    assert 'f"val_{k}"' in body


def test_validation_step_caches_image_domain_visuals() -> None:
    """F2 (smoke 2026-06-16): validation_step must cache ``_last_visual_pred`` /
    ``_last_visual_target`` (magnitude images) so train.py's override seam logs
    real reconstructions instead of falling back to a raw generator forward that
    raises (1-ch input → 2-ch conv) and yields "visual_samples never captured".
    """
    body = _validation_step_body()
    assert "self._last_visual_pred" in body
    assert "self._last_visual_target" in body
    # image-domain magnitude (the train.py seam treats these as image-domain)
    assert ".abs()" in body


def test_target_routed_through_image_domain_seam_both_paths() -> None:
    """F-kspace-real (smoke 2026-06-13): the svd-coil method_c arm delivers a
    k-space target; both ``_compute_losses_impl`` and ``validation_step`` must
    route it through ``_ensure_image_domain_target`` before the Digital Twin /
    loss / cached visuals, or the clean target / REAL reference is raw |k-space|
    and the FAKE collapses to black. The seam is a no-op for the rss_image
    distillation arms (eval_c2/c3/c7, exp_c4) via the SSOT domain decision.
    """
    # Both target-prep sites convert before the simulator is called.
    assert _SRC.count("_ensure_image_domain_target(target_complex)") >= 2, (
        "both _compute_losses_impl and validation_step must IFFT a k-space target"
    )
    # Each conversion precedes the digital-twin simulator call in its block.
    body = _validation_step_body()
    conv = body.index("_ensure_image_domain_target(target_complex)")
    sim = body.index("self.simulator(\n                    target_complex")
    assert conv < sim, "validation_step must convert the target BEFORE the twin"


def test_no_teacher_branch_logs_info_not_warning() -> None:
    anchor = "No teacher checkpoint configured"
    assert anchor in _SRC
    idx = _SRC.index(anchor)
    preceding = _SRC[max(0, idx - 300) : idx]
    assert "logger.info(" in preceding, (
        "no-teacher is a supported mode — it must log at INFO, not WARNING "
        "(CLAUDE.md #10; smoke audit 2026-06-03, F7b)"
    )
    assert "logger.warning(" not in preceding


def _bare_strategy_with_teacher(teacher_checkpoint):
    from spectramr.infrastructure.training.strategies.distillation_strategy import (
        ConcreteDistillationStrategy,
    )

    s = ConcreteDistillationStrategy.__new__(ConcreteDistillationStrategy)
    s.device = "cpu"
    s._teacher = None
    s.config = SimpleNamespace(
        training=SimpleNamespace(
            distillation=SimpleNamespace(teacher_checkpoint=teacher_checkpoint)
        ),
        model=SimpleNamespace(in_channels=1, out_channels=1, model_kwargs=None),
    )
    return s


def test_configured_teacher_load_failure_raises(monkeypatch) -> None:
    """When ``training.distillation.teacher_checkpoint`` IS set but the load fails,
    the strategy must RAISE — a run that explicitly requested distillation must not
    silently train as plain reconstruction (pitfall #16). Contrast with the
    unconfigured graceful mode above."""
    import spectramr.infrastructure.training.strategies.distillation_strategy as ds

    # A Linear stands in for the oracle UNet: the failure under test is the load.
    monkeypatch.setattr(ds, "_build_teacher", lambda config: torch.nn.Linear(1, 1))
    s = _bare_strategy_with_teacher("/nonexistent/teacher_checkpoint.pt")
    with pytest.raises(RuntimeError, match="[Tt]eacher"):
        s._load_teacher()


def test_unconfigured_teacher_is_graceful() -> None:
    """No ``training.distillation.teacher_checkpoint`` -> supported no-teacher mode,
    no raise, teacher None."""
    s = _bare_strategy_with_teacher(None)
    s._load_teacher()
    assert s._teacher is None


def test_no_distillation_block_is_the_no_teacher_mode() -> None:
    """``training.distillation`` defaults to ``None``: no teacher, no raise."""
    s = _bare_strategy_with_teacher(None)
    s.config.training.distillation = None
    s._load_teacher()
    assert s._teacher is None


def test_a_configured_teacher_loads_through_weights(tmp_path, monkeypatch) -> None:
    import spectramr.infrastructure.training.strategies.distillation_strategy as ds

    seen: dict = {}
    def fake_weights(ref, part, into, *, policy):
        seen.update(ref=ref, part=part, policy=policy)
        return SimpleNamespace(source=ref, meta={})

    monkeypatch.setattr(ds, "weights", fake_weights)
    monkeypatch.setattr(ds, "_build_teacher", lambda config: torch.nn.Linear(1, 1))
    s = _bare_strategy_with_teacher(str(tmp_path / "best.safetensors"))
    s._load_teacher()
    assert seen == {"ref": str(tmp_path / "best.safetensors"), "part": "generator", "policy": "overlap"}
    assert all(not p.requires_grad for p in s._teacher.parameters())


def test_the_student_latent_probe_reads_through_a_wrapper() -> None:
    """A DDP/DP wrapper's forward takes only ``*inputs, **kwargs``; probing it dropped the
    distillation term silently (#2629)."""
    from spectramr.infrastructure.training.strategies.distillation_strategy import (
        ConcreteDistillationStrategy,
    )

    class _Student(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(1, 1, 1)

        def forward(self, x, return_latent=False):
            return self.conv(x)

    wrapped = torch.nn.DataParallel(_Student())
    assert ConcreteDistillationStrategy._student_returns_latent(wrapped)
    assert not ConcreteDistillationStrategy._student_returns_latent(torch.nn.Conv2d(1, 1, 1))


# ── #183: train-side metrics on the pair validation_step scores ─────────────────


class _Twin:
    marker_mask = torch.ones(1, 1, 16, 16)

    def __call__(self, image):
        return image, torch.zeros_like(image), None


def _strategy_for_losses(iteration: int):
    from spectramr.core.metrics.computer import create_validation_metrics_computer
    from spectramr.infrastructure.training.loop_state import LoopState
    from spectramr.infrastructure.training.strategies.distillation_strategy import (
        ConcreteDistillationStrategy,
    )

    s = ConcreteDistillationStrategy.__new__(ConcreteDistillationStrategy)
    s.device = torch.device("cpu")
    s.config = SimpleNamespace()
    s.env = SimpleNamespace(generator=torch.nn.Conv2d(2, 2, 1))
    s.loop_state = LoopState(iteration=iteration, epoch=0)
    s.simulator = _Twin()
    s._teacher = None
    s._ensure_image_domain_target = lambda t: t
    s.loss_l1 = s.loss_ssim = s.loss_hfen = lambda p, t: (p - t).abs().mean()
    s.loss_marker = lambda p, t, **k: torch.zeros(())
    s._lambda_l1 = s._lambda_ssim = s._lambda_hfen = 1.0
    s._lambda_marker = s._lambda_distill = 0.0
    s._declared_weights = {"l1": 1.0}
    s._loss_weight_table = weight_table(s._declared_weights)
    s._training_computer = create_validation_metrics_computer(
        ["psnr", "complex_hfen", "phase_mse"], device="cpu"
    )
    return s


def test_a_training_step_reports_train_metrics_in_validation_units() -> None:
    s = _strategy_for_losses(iteration=1)
    target = torch.complex(torch.rand(2, 1, 16, 16), torch.rand(2, 1, 16, 16))
    out = s._compute_losses_impl(input_batch=target, target_batch=target, epoch=0)
    assert {"train_psnr", "train_complex_hfen", "train_phase_mse"} <= set(out)

    # The same untransformed real-stacked pair validation_step hands its computer.
    pred = s.generator_model(torch.cat([target.real, target.imag], dim=1)).detach()
    clean = torch.cat([target.real, target.imag], dim=1)
    expected = s._training_computer.compute(pred, clean)
    assert out["train_psnr"] == pytest.approx(expected["psnr"])


def test_an_off_cadence_or_eval_step_reports_no_train_metrics() -> None:
    target = torch.complex(torch.rand(2, 1, 16, 16), torch.rand(2, 1, 16, 16))
    off = _strategy_for_losses(iteration=101)
    assert "train_psnr" not in off._compute_losses_impl(target, target, epoch=0)
    ev = _strategy_for_losses(iteration=1)
    ev.generator_model.eval()
    assert "train_psnr" not in ev._compute_losses_impl(target, target, epoch=0)


# ── training.distillation.validation_input: real-corruption evaluation ─────────


class _TwinMustNotRun:
    marker_mask = torch.ones(1, 1, 16, 16)

    def __call__(self, image):
        raise AssertionError("validation_input='loaded' must not run the digital twin")


def _strategy_for_validation(validation_input: str):
    from spectramr.core.metrics.computer import create_validation_metrics_computer
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    config = SimpleNamespace(
        training=SimpleNamespace(
            strategy_class=None,
            training_mode="distillation",
            distillation=SimpleNamespace(teacher_checkpoint=None, validation_input=validation_input),
        )
    )
    cls = TrainingStrategyFactory().get_strategy_class(config)
    s = cls.__new__(cls)
    s.device = torch.device("cpu")
    s.config = config
    s.env = SimpleNamespace(generator=torch.nn.Conv2d(2, 2, 1))
    s.simulator = _TwinMustNotRun()
    s._ensure_image_domain_target = lambda t: t
    s._validation_computer = create_validation_metrics_computer(["psnr"], device="cpu")
    s._validation_input = cls._resolve_validation_input(config)
    return s


def test_loaded_validation_grades_the_loaded_scan_without_the_twin() -> None:
    s = _strategy_for_validation("loaded")
    real_motion = torch.rand(2, 2, 16, 16)
    clean = torch.rand(2, 2, 16, 16)
    out = s.validation_step(real_motion, clean)
    assert "val_psnr" in out

    # The student read the loaded scan: its prediction is the generator applied to it.
    expected = s._validation_computer.compute(s.generator_model(real_motion), clean)
    assert out["val_psnr"] == pytest.approx(float(expected["psnr"]))


def test_loaded_validation_refuses_a_reference_equal_to_the_input() -> None:
    s = _strategy_for_validation("loaded")
    scan = torch.rand(2, 2, 16, 16)
    with pytest.raises(RuntimeError, match="no clean"):
        s.validation_step(scan, scan.clone())


def test_digital_twin_validation_still_runs_the_twin() -> None:
    s = _strategy_for_validation("digital_twin")
    with pytest.raises(AssertionError, match="digital twin"):
        s.validation_step(torch.rand(2, 2, 16, 16), torch.rand(2, 2, 16, 16))


def test_an_unknown_validation_input_raises() -> None:
    with pytest.raises(ValueError, match="validation_input"):
        _strategy_for_validation("simulated")


def test_the_loss_converts_a_kspace_loader_target_itself() -> None:
    from spectramr.infrastructure.training.strategies.distillation_strategy import (
        ConcreteDistillationStrategy,
    )

    def cfg(mode):
        return SimpleNamespace(
            data=SimpleNamespace(
                dataset_type="kspace",
                processing=SimpleNamespace(enable_kspace_normalization=False),
                coils=SimpleNamespace(processing_mode=mode),
            )
        )

    assert ConcreteDistillationStrategy.converts_loader_target(cfg("svd"))
    assert not ConcreteDistillationStrategy.converts_loader_target(cfg("rss_image"))


def test_the_blind_student_is_pulled_towards_a_teacher_fed_at_its_training_scale() -> None:
    from spectramr.models.generators.cross_attention_oracle import CrossAttentionOracleUNet

    s = _strategy_for_losses(iteration=101)
    kwargs = {"features": [8, 16], "embedding_dim": 32, "num_heads": 4}
    s.env.generator = CrossAttentionOracleUNet(**kwargs)  # ty: ignore[invalid-argument-type]
    s._lambda_distill = s._declared_weights["distill"] = 1.0
    s._loss_weight_table = weight_table(s._declared_weights)
    teacher, seen = CrossAttentionOracleUNet(**kwargs), []  # ty: ignore[invalid-argument-type]

    def record(x, **kw):
        seen.append(x)
        return teacher(x, **kw)

    s._teacher = record
    target = 1e-3 * torch.complex(torch.rand(2, 1, 16, 16), torch.rand(2, 1, 16, 16))
    out = s._compute_losses_impl(target, target, epoch=0)
    assert out["loss_distill"] > 0
    out["g_total_loss"].backward()
    assert s.generator_model.token_proj.weight.grad.abs().sum() > 0
    real_stacked = torch.cat([target.real, target.imag], dim=1)
    assert torch.allclose(seen[0], real_stacked / target.abs().max())
