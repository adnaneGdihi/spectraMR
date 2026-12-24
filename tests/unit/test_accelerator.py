"""Unit tests for :mod:`spectramr.accelerator`.

The accelerator module wires three concerns together:

* Process-level torch / numpy / random seeding via
  ``initialize_accelerator``.
* Cache-directory plumbing (``TMPDIR``, ``TORCH_HOME``,
  ``CUDA_CACHE_CONFIG``) using :func:`resolve_cache_root` from the
  config layer.

The tests run on CPU only — we patch ``torch.cuda.is_available`` to
``False`` and exercise the fallback branch.
"""

from __future__ import annotations

import importlib
import os
import random
from pathlib import Path

import numpy as np
import pytest
import torch

import spectramr.accelerator as accelerator_mod
from spectramr.accelerator import initialize_accelerator, seed_everything
from spectramr.core.seeding import Determinism, SeedPlan

# ── Fixtures ───────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Each test gets its own ``TMPDIR`` / cache root and a fresh seed
    state so we don't pollute the host environment or other tests."""
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    # Force resolve_cache_root() to use TMPDIR rather than ~/.cache/.
    monkeypatch.delenv("SPECTRAMR_CACHE_ROOT", raising=False)
    # Pop any stale settings from earlier tests so initialize_accelerator
    # re-applies the setdefault chain.
    for key in ("TORCH_HOME", "CUDA_CACHE_CONFIG", "PYTORCH_CUDA_ALLOC_CONF"):
        monkeypatch.delenv(key, raising=False)
    return tmp_path


@pytest.fixture
def force_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pretend CUDA is not available so the fallback branch is taken."""
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("FORCE_CPU", raising=False)  # the CPU lane exports it


# ── initialize_accelerator — CPU branch ────────────────────────────


class TestInitializeAcceleratorCPU:
    def test_cpu_returns_cpu_device(self, force_cpu: None) -> None:
        import torch

        device = initialize_accelerator("cpu", SeedPlan(master=42))
        assert isinstance(device, torch.device)
        assert device.type == "cpu"

    def test_cuda_request_raises_without_gpu(self, force_cpu: None) -> None:
        """Regression: a cuda request on a GPU-less host must RAISE.

        Pre-fix this fell back to CPU with a warning, so an sbatch that lost its
        GPU allocation ran ~100x slower and still reported success. The
        accelerated-run contract refuses to degrade silently.
        """
        from spectramr.core.compute_device import AcceleratorRequiredError

        with pytest.raises(AcceleratorRequiredError, match="CUDA is not available"):
            initialize_accelerator("cuda", SeedPlan(master=42))

    def test_auto_raises_on_heavy_pipeline_without_gpu(
        self, force_cpu: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``auto`` must not quietly mean "cpu" for a training run."""
        from spectramr.core.compute_device import AcceleratorRequiredError

        # The CPU test array exports FORCE_CPU=true, which is the sanctioned opt-in.
        monkeypatch.delenv("FORCE_CPU", raising=False)
        with pytest.raises(AcceleratorRequiredError, match="no accelerator"):
            initialize_accelerator("auto", SeedPlan(master=42), pipeline="train")

    def test_force_cpu_env_permits_cpu_run(
        self, force_cpu: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The sanctioned opt-out: the user dictates CPU explicitly."""
        monkeypatch.setenv("FORCE_CPU", "true")
        device = initialize_accelerator("auto", SeedPlan(master=42), pipeline="train")
        assert device.type == "cpu"

    def test_rank_offset_applied_to_seed(
        self, monkeypatch: pytest.MonkeyPatch, force_cpu: None
    ) -> None:
        seen: list[int] = []
        import torch

        monkeypatch.setattr(torch, "manual_seed", lambda v: seen.append(v))
        initialize_accelerator("cpu", SeedPlan(master=100, data_rank=3))
        assert seen == [103], "Per-rank seed must be seed + rank"

    def test_plan_master_applies_the_same_draws_as_the_seed_number(
        self, force_cpu: None
    ) -> None:
        """``SeedPlan(master=42)`` seeds torch, numpy and the global RNG exactly as seed 42 did."""
        seed_everything(42)
        expected_t, expected_np = torch.randn(4), np.random.rand(4)
        initialize_accelerator("cpu", SeedPlan(master=42))
        assert torch.initial_seed() == 42
        assert torch.equal(torch.randn(4), expected_t)
        assert (np.random.rand(4) == expected_np).all()


# ── initialize_accelerator — cache directory plumbing ──────────────


class TestInitializeAcceleratorCachePaths:
    def test_torch_home_and_cuda_cache_set_under_tmpdir(
        self, force_cpu: None, tmp_path: Path
    ) -> None:
        initialize_accelerator("cpu", SeedPlan(master=42))
        # resolve_cache_root reads TMPDIR (from the fixture) and tacks
        # on `spectramr_cache`. Both env vars must be set AND on disk.
        torch_home = os.environ.get("TORCH_HOME")
        cuda_cache = os.environ.get("CUDA_CACHE_CONFIG")
        assert torch_home is not None
        assert cuda_cache is not None
        # Both paths exist as directories — initialize_accelerator
        # mkdir-s them.
        assert Path(torch_home).is_dir()
        assert Path(cuda_cache).is_dir()
        # Both roots are under the test's tmp_path.
        assert str(tmp_path) in torch_home
        assert str(tmp_path) in cuda_cache

    def test_pytorch_cuda_alloc_conf_set_when_unset(self, force_cpu: None) -> None:
        # The default is the GC threshold alone: expandable_segments remaps memory and idles the GPU.
        initialize_accelerator("cpu", SeedPlan(master=42))
        value = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
        assert value == "garbage_collection_threshold:0.9", value

    def test_pytorch_cuda_alloc_conf_preserved_when_already_set(
        self, force_cpu: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # User-set value must not be overwritten.
        monkeypatch.setenv(
            "PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8"
        )
        initialize_accelerator("cpu", SeedPlan(master=42))
        assert (
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] == "garbage_collection_threshold:0.8"
        )


# ── Module surface ─────────────────────────────────────────────────


def test_module_exports_documented_symbols() -> None:
    """Public symbols imported by the rest of the codebase must stay
    importable."""
    assert hasattr(accelerator_mod, "initialize_accelerator")


def test_module_reloads_cleanly() -> None:
    """A reload must not raise — defensive guard against accidental
    module-level side effects (e.g. eager CUDA init)."""
    importlib.reload(accelerator_mod)


# ── cuDNN determinism consistency (2026-06 infra audit) ────────────


def test_cudnn_flags_consistent_when_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``initialize_accelerator`` with a deterministic plan must NOT leave the
    contradictory ``benchmark=True`` + ``deterministic=True`` pair the old
    SSOT set. Deterministic means benchmark OFF.
    """
    import types as _types

    fake_cudnn = _types.SimpleNamespace(enabled=True, benchmark=None, deterministic=None)
    monkeypatch.setattr(torch.backends, "cudnn", fake_cudnn, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *a, **k: None)
    monkeypatch.setattr("spectramr.core.io_device.cuda_feature_built", lambda: True)
    monkeypatch.setattr(
        torch, "use_deterministic_algorithms", lambda *a, **k: None, raising=False
    )

    accelerator_mod.initialize_accelerator("cuda", SeedPlan(master=1, determinism=Determinism.WARN))

    assert fake_cudnn.deterministic is True
    assert fake_cudnn.benchmark is False  # the old code set this True — the bug


def test_cudnn_benchmark_enabled_when_not_deterministic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opting out of determinism enables the autotuner for speed."""
    import types as _types

    fake_cudnn = _types.SimpleNamespace(enabled=True, benchmark=None, deterministic=None)
    monkeypatch.setattr(torch.backends, "cudnn", fake_cudnn, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *a, **k: None)
    monkeypatch.setattr("spectramr.core.io_device.cuda_feature_built", lambda: True)
    monkeypatch.setattr(
        torch, "use_deterministic_algorithms", lambda *a, **k: None, raising=False
    )

    accelerator_mod.initialize_accelerator("cuda", SeedPlan(master=1, determinism=Determinism.OFF))

    assert fake_cudnn.benchmark is True
    assert fake_cudnn.deterministic is False


def test_a_cuda_run_keeps_the_io_kernels_under_its_cache_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    kept: list[tuple[str, Path]] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda *a, **k: None)
    monkeypatch.setattr("spectramr.core.io_device.cuda_feature_built", lambda: True)
    monkeypatch.setattr(accelerator_mod, "keep_compiled_kernels", lambda *a: kept.append(a))

    accelerator_mod.initialize_accelerator("cuda", SeedPlan(master=1))

    assert [(str(d).split(":")[0], root) for d, root in kept] == [
        ("cuda", tmp_path / "spectramr_cache")
    ]


def test_determinism_policy_applies_on_cpu_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``use_deterministic_algorithms`` must be requested even without CUDA.

    The hardcoded main.py override this SSOT absorbed applied determinism
    unconditionally; CPU ops (scatter/index reductions) also have
    non-deterministic variants, so the policy cannot live behind the
    cuda-available gate.
    """
    import types as _types

    fake_cudnn = _types.SimpleNamespace(enabled=True, benchmark=None, deterministic=None)
    monkeypatch.setattr(torch.backends, "cudnn", fake_cudnn, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    calls: list[tuple] = []
    monkeypatch.setattr(
        torch,
        "use_deterministic_algorithms",
        lambda *a, **k: calls.append((a, k)),
        raising=False,
    )

    device = accelerator_mod.initialize_accelerator("cpu", SeedPlan(master=7, determinism=Determinism.WARN))

    assert device.type == "cpu"
    assert calls, "use_deterministic_algorithms never requested on CPU"
    assert calls[0][0] == (True,)
    assert calls[0][1].get("warn_only") is True
    assert fake_cudnn.benchmark is False
    assert fake_cudnn.deterministic is True


# ── seed_everything — the shared seeding SSOT (2026-07 unification) ─


class TestSeedEverything:
    """``seed_everything`` wraps ``seed_libraries``, the one owner the CLI
    entry (``initialize_accelerator``) and the training pipeline both reach."""

    def test_reproducible_across_torch_numpy_random(self, force_cpu: None) -> None:
        import torch

        seed_everything(123)
        t_a, np_a, py_a = torch.randn(4), np.random.rand(4), random.random()
        seed_everything(123)
        t_b, np_b, py_b = torch.randn(4), np.random.rand(4), random.random()
        assert torch.equal(t_a, t_b)
        assert (np_a == np_b).all()
        assert py_a == py_b

    def test_returns_rank_offset_seed(self, force_cpu: None) -> None:
        assert seed_everything(100, rank=0) == 100
        assert seed_everything(100, rank=3) == 103

    def test_rank_offset_changes_state(self, force_cpu: None) -> None:
        import torch

        seed_everything(50, rank=0)
        a = torch.randn(4)
        seed_everything(50, rank=1)
        b = torch.randn(4)
        assert not torch.equal(a, b), "rank offset must diversify per-rank RNG"

    def test_deterministic_true_sets_policy_incl_use_deterministic(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import types as _types

        fake_cudnn = _types.SimpleNamespace(enabled=True, benchmark=None, deterministic=None)
        monkeypatch.setattr(torch.backends, "cudnn", fake_cudnn, raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        calls: list[tuple] = []
        monkeypatch.setattr(
            torch,
            "use_deterministic_algorithms",
            lambda *a, **k: calls.append((a, k)),
            raising=False,
        )

        seed_everything(7, deterministic=True)

        assert fake_cudnn.benchmark is False
        assert fake_cudnn.deterministic is True
        # The exact call the pipeline seeding previously OMITTED.
        assert calls and calls[0][0] == (True,)
        assert calls[0][1].get("warn_only") is True

    def test_deterministic_false_enables_autotuner(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import types as _types

        fake_cudnn = _types.SimpleNamespace(enabled=True, benchmark=None, deterministic=None)
        monkeypatch.setattr(torch.backends, "cudnn", fake_cudnn, raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        seed_everything(7, deterministic=False)
        assert fake_cudnn.benchmark is True
        assert fake_cudnn.deterministic is False


class TestTF32HasOneOwner:
    """TF32 and ``cudnn.benchmark`` had two writers with opposite intent.

    ``training_utils.initialize_device`` set ``matmul.allow_tf32 = True`` AND
    ``cudnn.benchmark = True`` unconditionally, while ``seed_everything`` sets
    ``benchmark = not deterministic``. ``initialize_device`` is reached lazily
    through ``_DEFAULT_DEVICE``, so whichever ran last won and a run that asked
    for determinism could be silently un-determinized.
    """

    def test_tf32_defaults_to_off(self, restore_cudnn_flags) -> None:
        """A caller that forgets the config gets true fp32, not torch's cuDNN TF32."""
        torch.backends.cudnn.allow_tf32 = True
        seed_everything(7)
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        assert torch.get_float32_matmul_precision() == "highest"

    def test_tf32_opt_in(self, restore_cudnn_flags) -> None:
        seed_everything(7, allow_tf32=True, float32_matmul_precision="high")
        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"

    def test_incoherent_pair_raises(self, restore_cudnn_flags) -> None:
        from spectramr.core.fp32_precision import Fp32PrecisionMismatchError

        with pytest.raises(Fp32PrecisionMismatchError):
            seed_everything(7, allow_tf32=False, float32_matmul_precision="high")

    def test_tf32_is_orthogonal_to_determinism(self, restore_cudnn_flags) -> None:
        """TF32 is reproducible, merely lower-precision, so a deterministic run
        may opt in without losing its cuDNN determinism."""
        seed_everything(
            7, deterministic=True, allow_tf32=True, float32_matmul_precision="high"
        )
        assert torch.backends.cudnn.benchmark is False
        assert torch.backends.cudnn.deterministic is True
        assert torch.backends.cuda.matmul.allow_tf32 is True

    def test_log_line_names_the_config_source(
        self, restore_cudnn_flags, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("INFO", logger="spectramr.accelerator"):
            seed_everything(7, precision_source="optimization.precision")
        assert "float32_matmul_precision=highest (source=optimization.precision)" in caplog.text

    def test_resolved_fp32_precision_reads_the_precision_block(self) -> None:
        from spectramr.accelerator import resolved_fp32_precision
        from spectramr.config.settings import TrainingSettings

        settings = TrainingSettings(
            model={},
            data={},
            logging={},
            optimization={
                "precision": {"allow_tf32": True, "float32_matmul_precision": "medium"}
            },
        )
        assert resolved_fp32_precision(settings) == {
            "allow_tf32": True,
            "float32_matmul_precision": "medium",
            "precision_source": "optimization.precision",
        }

    def test_initialize_device_no_longer_writes_the_backends(self) -> None:
        """The second writer is gone.

        Asserted on the SOURCE because the branch only runs on a CUDA host, so a
        CPU test cannot otherwise observe that the lines are absent. Matched as
        an ASSIGNMENT rather than a substring: the function still *names* both
        symbols, in the comment explaining why it no longer sets them, and a
        substring test would forbid that explanation.
        """
        import ast
        import inspect
        import textwrap

        from spectramr.infrastructure.training.utils import training_utils

        tree = ast.parse(
            textwrap.dedent(inspect.getsource(training_utils.initialize_device))
        )
        written = {
            ast.unparse(target)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            for target in node.targets
            if isinstance(target, ast.Attribute)
        }
        offenders = {t for t in written if "allow_tf32" in t or "benchmark" in t}
        assert (
            not offenders
        ), f"initialize_device writes torch.backends again: {offenders}"


# ── training.enable_cudnn ─────────────────────────────────────────


@pytest.fixture
def restore_cudnn_flags():
    """Real cuDNN globals are process-wide; restore them so no test leaks."""
    cudnn = torch.backends.cudnn
    saved = (cudnn.enabled, cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32)
    saved_precision = torch.get_float32_matmul_precision()
    saved_algos = (
        torch.are_deterministic_algorithms_enabled(),
        torch.is_deterministic_algorithms_warn_only_enabled(),
    )
    yield
    cudnn.enabled, cudnn.benchmark, cudnn.deterministic, cudnn.allow_tf32 = saved
    torch.set_float32_matmul_precision(saved_precision)
    torch.use_deterministic_algorithms(saved_algos[0], warn_only=saved_algos[1])


class TestCudnnEnabledKnob:
    def test_default_keeps_cudnn_on(self, force_cpu: None, restore_cudnn_flags) -> None:
        torch.backends.cudnn.enabled = False
        initialize_accelerator("cpu", SeedPlan(master=1))
        assert torch.backends.cudnn.enabled is True

    def test_false_disables_cudnn_and_autotuner_and_warns(
        self, force_cpu: None, restore_cudnn_flags, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level("WARNING", logger=accelerator_mod.logger.name):
            initialize_accelerator("cpu", SeedPlan(master=1, determinism=Determinism.OFF), enable_cudnn=False)
        assert torch.backends.cudnn.enabled is False
        assert torch.backends.cudnn.benchmark is False
        warnings = [r for r in caplog.records if r.levelname == "WARNING"]
        assert any("cuDNN disabled by configuration" in r.getMessage() for r in warnings)

    def test_reseed_does_not_reenable_autotuner_without_cudnn(
        self, force_cpu: None, restore_cudnn_flags
    ) -> None:
        """The pipeline re-seeds via seed_libraries after the accelerator."""
        torch.backends.cudnn.enabled = False
        seed_everything(7, deterministic=False)
        assert torch.backends.cudnn.benchmark is False
        assert torch.backends.cudnn.enabled is False


def test_strict_determinism_makes_a_nondeterministic_op_raise(restore_cudnn_flags, monkeypatch) -> None:
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_everything(0, deterministic="strict")
    assert not torch.is_deterministic_algorithms_warn_only_enabled()
    with pytest.raises(RuntimeError, match="deterministic"):
        torch.zeros(4).put_(torch.tensor([0, 0]), torch.tensor([1.0, 2.0]))
    seed_everything(0, deterministic=True)
    assert torch.is_deterministic_algorithms_warn_only_enabled()
