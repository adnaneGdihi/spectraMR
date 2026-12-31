"""Tests for the ``run_training_pipeline`` env/strategy injection seam (WS-A).

When a caller (e.g. ``spectramr.api.fit``) supplies a pre-built
:class:`TrainingEnvironment`, the pipeline must skip the config-driven
``TrainingEnvironmentDirector`` and drive the SAME loop on the injected env.
The loop itself is stubbed here so these stay fast unit tests; what they pin is
the injection branch + the dict-config normalization (which previously crashed
because ``config.seed`` was read before the dict→settings cast).
"""

from __future__ import annotations

from types import SimpleNamespace

import json
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import spectramr.pipelines.training as train_mod
from spectramr.pipelines.training.pipeline import bootstrap_phase
from spectramr.pipelines.training.pipeline import environment
from spectramr.pipelines.training.pipeline import execute
from spectramr.pipelines.training.pipeline import finalise
from spectramr.pipelines.training.pipeline import resume
from spectramr.pipelines.training.pipeline import run_artifacts
from spectramr.pipelines.training.pipeline import run_summary
from spectramr.pipelines.training.pipeline import seeding
from spectramr.pipelines.training.pipeline import strategy_phase
from spectramr.pipelines.training.validation import run as validation_run
from spectramr.pipelines.training.validation import aggregation
from spectramr.pipelines.training.validation import collectives
from spectramr.pipelines.training.validation import render
from spectramr.pipelines.training.validation import staging
from spectramr.pipelines.training.validation import setup as validation_setup
from tests.fixtures.pipeline_source import pipeline_source
from spectramr.pipelines.training.validation import summary as validation_summary
from spectramr.infrastructure.training import validation_rows
from spectramr.pipelines.training.validation import twin
from spectramr.infrastructure.reporting import run_hook
from spectramr.pipelines.training import gates
import spectramr.pipelines.training.loop.runner as training_loop_mod
from spectramr.pipelines.training.loop import cadence as loop_cadence
from spectramr.pipelines.training.loop import execute as loop_execute
from spectramr.config.settings import TrainingSettings
from spectramr.core.execution_ledger import ExecutionLedger
from tests.fixtures.loop_source import getsource
from spectramr.infrastructure.training.builders.environment import TrainingEnvironment


def _config_dict(tmp_path) -> dict:
    return {
        "model": {"model_type": "unet"},
        "data": {"dataset_type": "synthetic"},
        "optimization": {},
        "logging": {},
        "checkpoint": {},
        "losses": {
            "policy": {"output_domain": "image"},
            "image_losses": [{"name": "l1", "weight": 1.0}],
        },
        "training": {
            "strategy_class": "reconstruction",
            "output_dir": str(tmp_path),
            "epochs": 1,
        },
    }


def _env(cfg) -> TrainingEnvironment:
    model = nn.Conv2d(2, 2, 3, padding=1)
    loader = DataLoader(TensorDataset(torch.randn(2, 2, 8, 8)), batch_size=1)
    return TrainingEnvironment.from_components(
        config=cfg,
        models={"generator": model},
        optimizers={"opt_g": torch.optim.Adam(model.parameters())},
        losses={"l1": nn.L1Loss()},
        data_loaders={"train": loader, "val": loader},
        device="cpu",
    )


def test_injected_env_skips_director(monkeypatch, tmp_path):
    cfg = TrainingSettings.settings_from_dict(_config_dict(tmp_path))
    env = _env(cfg)

    def _boom(*a, **k):
        raise AssertionError("TrainingEnvironmentDirector must not run when env is injected")

    monkeypatch.setattr(environment, "TrainingEnvironmentDirector", _boom)
    monkeypatch.setattr(
        training_loop_mod,
        "_execute_training_loop",
        lambda *a, **k: {"success": True, "iterations_completed": 0},
    )

    result = train_mod.run_training_pipeline(cfg, env=env, device="cpu")
    assert result["success"] is True


def test_dict_config_is_normalized(monkeypatch, tmp_path):
    """A dict config must be normalized via settings_from_dict at the top (so
    ``config.seed`` no longer crashes) and reach the loop."""
    monkeypatch.setattr(environment, "TrainingEnvironmentDirector", lambda *a, **k: _RaiseOnBuild())
    monkeypatch.setattr(
        training_loop_mod,
        "_execute_training_loop",
        lambda *a, **k: {"success": True, "iterations_completed": 0},
    )
    cfg_dict = _config_dict(tmp_path)
    cfg = TrainingSettings.settings_from_dict(cfg_dict)
    env = _env(cfg)
    # Pass the raw DICT (not the settings object) — exercises the normalization.
    result = train_mod.run_training_pipeline(cfg_dict, env=env, device="cpu")
    assert result["success"] is True


def test_scheduler_cadence_reads_step_executor_not_dead_trainer():
    """The LR-scheduler-cadence gradient-accumulation read goes through
    ``strategy.step_executor`` (L1 post-merge fix). #131 renamed the attribute
    ``self.trainer`` → ``self.step_executor``; a stale
    ``getattr(strategy, "trainer", None)`` would always resolve to ``None`` — an
    inert dead read (pitfall #16) that silently falls back to the config value.
    """
    import inspect

    # The loop body moved to pipelines/training_loop.py (WS-3 PR-2), and the
    # read then moved AGAIN out of ``_execute_training_loop`` and into the
    # dedicated ``resolve_scheduler_cadence`` -- because that site now reads two
    # attributes off the executor, preferring the CONFIGURED
    # ``requested_gradient_accumulation_steps`` over the negotiated one that
    # DeepSpeed forces to 1. So this follows the read to its new home rather
    # than pinning the caller: what the docstring above is actually about is
    # that the receiver is ``step_executor`` and never the renamed-away
    # ``trainer``, and that is a property of the resolver.
    src = inspect.getsource(loop_cadence.resolve_scheduler_cadence)
    assert 'getattr(strategy, "step_executor", None)' in src
    assert 'getattr(strategy, "trainer", None)' not in src

    # ...and the resolver is not orphaned. A correct read that nobody calls is
    # the same dead-read pitfall (#16) in a different place, which is exactly
    # what this test exists to catch.
    caller = getsource(loop_execute._execute_training_loop)
    assert "resolve_scheduler_cadence(strategy, config)" in caller
    assert 'getattr(strategy, "trainer", None)' not in caller


def test_startup_summary_is_emitted_before_the_logging_level_is_configured(monkeypatch, tmp_path):
    """The parallelism/knobs summary must precede ``bootstrap.build_container``.

    ``build_container`` runs ``LoggingService.setup``, which pushes
    ``logging.sinks.level`` onto the root logger, every existing logger AND
    every handler. Any INFO emitted after it is discarded on an arm setting
    ``level: warning`` -- which is what erased every configuration line from
    the attention_shootout runs. Ordering is the entire mechanism here, so it
    is what this pins; moving the call below the container silently restores
    the bug with no test failing on content alone.
    """
    order: list[str] = []
    real_build = bootstrap_phase.bootstrap.build_container

    def _record_summary(config, logger=None):
        order.append("summary")

    def _record_container(*args, **kwargs):
        order.append("container")
        return real_build(*args, **kwargs)

    monkeypatch.setattr(
        "spectramr.infrastructure.logging.provenance.log_startup_summary",
        _record_summary,
    )
    monkeypatch.setattr(bootstrap_phase.bootstrap, "build_container", _record_container)
    monkeypatch.setattr(
        training_loop_mod,
        "_execute_training_loop",
        lambda *a, **k: {"success": True, "iterations_completed": 0},
    )

    cfg = TrainingSettings.settings_from_dict(_config_dict(tmp_path))
    train_mod.run_training_pipeline(cfg, env=_env(cfg), device="cpu")

    assert order[:2] == ["summary", "container"], (
        f"startup summary must precede the container build, got {order}"
    )


def test_startup_summary_reports_parallelism_and_cost_knobs(monkeypatch, tmp_path, caplog):
    """Content check with the real renderer, complementing the ordering test.

    Both lines have to survive to the console: the parallelism line is the one
    the user asked for, and the knobs line is what makes an applied ``-O``
    checkable against what the arm declared.
    """
    monkeypatch.setattr(
        training_loop_mod,
        "_execute_training_loop",
        lambda *a, **k: {"success": True, "iterations_completed": 0},
    )
    cfg = TrainingSettings.settings_from_dict(_config_dict(tmp_path))
    with caplog.at_level("INFO", logger=seeding.__name__):
        train_mod.run_training_pipeline(cfg, env=_env(cfg), device="cpu")

    messages = [r.getMessage() for r in caplog.records]
    parallel = [m for m in messages if m.startswith("parallel   :")]
    knobs = [m for m in messages if m.startswith("knobs      :")]
    assert parallel, f"no parallelism line in {messages[:12]}"
    assert knobs, f"no knobs line in {messages[:12]}"
    assert "world=" in parallel[0]
    assert "grad_ckpt=" in knobs[0]
    assert "amp=" in knobs[0]


class _RaiseOnBuild:
    def build_environment(self):  # pragma: no cover - should never be called
        raise AssertionError("director build must be skipped when env is injected")


# ---------------------------------------------------------------------------
# DDP validation-metric reduction
# ---------------------------------------------------------------------------
# Under DDP the val loader is wrapped in a DistributedSampler (shards + pads),
# so each rank's val_accum / val_count cover only its shard. _run_validation
# finalised ``v_sum / val_count`` on the LOCAL shard and never all-reduced, so
# rank-0 reported (and early-stopped on) one padded shard's metric. The fix
# sums per-rank metric sums and counts before dividing.


def test_all_reduce_val_metrics_noop_without_process_group():
    """On the default single-process path (no process group) the reducer is a
    no-op: returns the accumulators and count unchanged."""
    accum = {"psnr": 20.0, "l1": 4.0}
    finite = {"psnr": 7.0, "l1": 6.0}
    seen = {"psnr": 7.0, "l1": 7.0}
    out_accum, out_finite, out_seen, out_count = collectives._all_reduce_val_metrics(
        accum, finite, seen, 7, torch.device("cpu")
    )
    assert out_count == 7
    assert out_accum == {"psnr": 20.0, "l1": 4.0}
    assert out_finite == {"psnr": 7.0, "l1": 6.0}
    assert out_seen == {"psnr": 7.0, "l1": 7.0}


def test_all_reduce_val_metrics_single_rank_identity():
    """With a real (world_size=1) process group the reducer runs the dist
    branch; all-reduce-SUM is the identity for a single rank, and tensor
    accumulators are coerced to float scalars."""
    import os
    import socket

    import torch.distributed as dist

    if not dist.is_available():
        pytest.skip("torch.distributed unavailable")

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ["MASTER_PORT"] = str(port)
    try:
        dist.init_process_group(backend="gloo", rank=0, world_size=1)
    except Exception as exc:  # pragma: no cover - env-dependent
        pytest.skip(f"could not init gloo process group: {exc}")
    try:
        accum = {"psnr": 20.0, "l1": torch.tensor(4.0)}
        finite = {"psnr": 8.0, "l1": torch.tensor(7.0)}
        seen = {"psnr": 8.0, "l1": 8.0}
        out_accum, out_finite, out_seen, out_count = collectives._all_reduce_val_metrics(
            accum, finite, seen, 8, torch.device("cpu")
        )
        assert out_seen == {"psnr": pytest.approx(8.0), "l1": pytest.approx(8.0)}
        assert out_count == 8
        assert out_accum["psnr"] == pytest.approx(20.0)
        assert out_accum["l1"] == pytest.approx(4.0)  # tensor coerced to float
        assert out_finite == {"psnr": pytest.approx(8.0), "l1": pytest.approx(7.0)}
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# Validation 5D→4D preprocessing gated on spatial_dims (2026-07 ldm slab arms)
# ---------------------------------------------------------------------------
# The depth-into-batch flatten "for 2D networks" was unconditional, so the
# volumetric SLAT slab→volume VAE (spatial_dims=3) had its 5D [B,C,H,W,D] slab
# collapsed to [B*D,C,H,W]; the generator then re-inflated depth via d_out,
# desyncing the 5D pred from the flattened 4D target and tripping vae.py:340.


def _cfg(spatial_dims: int) -> SimpleNamespace:
    # patch_size H,W == input H,W so the square-pad step never fires here.
    from spectramr.config.schemas.model import ModelConfigSchema

    return SimpleNamespace(
        model=ModelConfigSchema(model_type="standard_unet", spatial_dims=spatial_dims),
        data=SimpleNamespace(sampling=SimpleNamespace(patch_size=[32, 32, 3])),
    )


def test_preprocess_validation_tensor_keeps_5d_for_volumetric():
    """spatial_dims=3 (volumetric): the 5D slab is preserved so pred matches
    the 5D target — no depth-into-batch flatten."""
    t = torch.randn(1, 1, 32, 32, 3)
    out = staging._preprocess_validation_tensor(t, _cfg(spatial_dims=3))
    assert out.shape == (1, 1, 32, 32, 3)


def test_preprocess_validation_tensor_keeps_5d_depth1_for_volumetric():
    """The sparse_vae_slab arm has depth==1 (d_in=1). B*D==1 makes the flatten
    LOOK like a batch no-op, but it silently drops the trailing depth dim, so
    the generator re-inflates it (d_out=1) → 5D pred vs 4D target. Preserving
    the 5D slab keeps pred and target both [1,1,H,W,1]."""
    t = torch.randn(1, 1, 32, 32, 1)
    out = staging._preprocess_validation_tensor(t, _cfg(spatial_dims=3))
    assert out.shape == (1, 1, 32, 32, 1)


def test_preprocess_validation_tensor_flattens_5d_for_2d_net():
    """spatial_dims=2 (2D net): depth folds into batch, historical behaviour."""
    t = torch.randn(1, 1, 32, 32, 3)
    out = staging._preprocess_validation_tensor(t, _cfg(spatial_dims=2))
    assert out.shape == (3, 1, 32, 32)


def test_model_schema_defaults_spatial_dims_to_2_for_undeclared_2d_arms():
    """A 2D arm that never declares spatial_dims still flattens.

    ``_preprocess_validation_tensor`` now reads ``config.model.spatial_dims``
    directly (SSOT #368) instead of a getattr(..., 2) fallback -- the default
    ``2`` lives in the schema, not the pipeline. So an arm that omits the key
    still gets 2 from ``ModelConfigSchema`` and its 5D slab folds into the batch
    (that flatten is covered by test_..._flattens_5d_for_2d_net above). This pins
    the guarantee that makes the direct read safe."""
    from spectramr.config.schemas.model import ModelConfigSchema

    assert ModelConfigSchema().spatial_dims == 2


class TestVisualCaptureMissEscalation:
    """A run that saves no validation image must eventually say so at ERROR level.

    `mrixfields_field_cocycle_ablate_cocycle` logged the per-pass WARNING 49 times
    across an 8-hour run, saved zero images, and still reported ``status: OK`` — the
    crash detectors key on the training loss, so an image-less run is pitfall #10 at
    the artefact layer. The contact sheet then showed a PREVIOUS run's pictures.
    """

    def test_limit_is_small_enough_to_catch_a_broken_seam(self) -> None:
        from spectramr.pipelines.training.validation.capture_state import (
            _VISUAL_CAPTURE_MISS_LIMIT,
        )

        # One miss can be a fluke (an odd batch); a handful in a row cannot.
        assert 2 <= _VISUAL_CAPTURE_MISS_LIMIT <= 5

    def test_the_counter_survives_a_frozen_carrier(self) -> None:
        """The escalation must work against the objects production actually has.

        The sibling test below proves the ARITHMETIC on a ``SimpleNamespace``,
        which accepts any attribute. Production does not: the counters were
        being set on ``pipeline``, the ``TrainingEnvironment``, which is a
        ``@dataclass(frozen=True)``. Every assignment raised

            FrozenInstanceError: cannot assign to field '_visual_capture_misses'

        and since the assignment sits INSIDE the "we wanted images and got none"
        branch, the instrumentation meant to surface a silent skip crashed the
        run at the exact moment it was supposed to report one. Seven of the
        eleven paradigms in ``tests/smoke/test_fit_paradigms_smoke.py`` died on
        it, while the arithmetic test stayed green -- a mutable stand-in cannot
        fail the way the real carrier does.

        So this exercises ``_visual_capture_state`` against a frozen dataclass
        AND asserts the state persists across calls, which is what makes a
        *consecutive* count meaningful.
        """
        import dataclasses

        from spectramr.pipelines.training.validation.capture_state import (
            _VISUAL_CAPTURE_MISS_LIMIT,
            _visual_capture_state,
        )

        @dataclasses.dataclass(frozen=True)
        class FrozenCarrier:
            name: str = "env"

        carrier = FrozenCarrier()
        # The old code did `carrier._visual_capture_misses = 1` here and raised.
        with pytest.raises(dataclasses.FrozenInstanceError):
            carrier._visual_capture_misses = 1

        for expected in range(1, _VISUAL_CAPTURE_MISS_LIMIT + 1):
            state = _visual_capture_state(carrier)
            state["misses"] = state.get("misses", 0) + 1
            assert state["misses"] == expected, "state must persist across calls"

        _visual_capture_state(carrier)["misses"] = 0
        assert _visual_capture_state(carrier)["misses"] == 0

        # Two carriers must not share a counter, or one arm's misses would
        # escalate against another's.
        other = FrozenCarrier(name="other")
        _visual_capture_state(other)["misses"] = 7
        assert _visual_capture_state(carrier)["misses"] == 0

    def test_consecutive_misses_reach_the_limit_and_a_hit_resets(self) -> None:
        """Pins the counter contract the escalation branch in _run_validation uses."""
        from types import SimpleNamespace

        from spectramr.pipelines.training.validation.capture_state import (
            _VISUAL_CAPTURE_MISS_LIMIT,
        )

        pipeline = SimpleNamespace()
        escalations = 0
        # Three misses, one successful capture, then three more misses.
        for captured in (
            [False] * _VISUAL_CAPTURE_MISS_LIMIT + [True] + [False] * _VISUAL_CAPTURE_MISS_LIMIT
        ):
            if not captured:
                misses = getattr(pipeline, "_visual_capture_misses", 0) + 1
                pipeline._visual_capture_misses = misses
                if misses == _VISUAL_CAPTURE_MISS_LIMIT:
                    escalations += 1
            else:
                pipeline._visual_capture_misses = 0
        # Escalates once per unbroken run of misses, not once per miss.
        assert escalations == 2


class TestVisualCaptureInputs:
    """``visual_capture_inputs``: the tensors and context the validation image is rendered on.

    EI multi-coil and Robust-SSDU raised inside ``_validation_forward`` on the bare
    context, so their runs reported metrics and saved no validation image (#2431).
    """

    _X = torch.zeros(1, 2, 4, 4)
    _Y = torch.ones(1, 2, 4, 4)

    def _batch(self) -> dict:
        return {"input": self._X, "target": self._Y, "field_strength_target": torch.tensor([7.0])}

    def test_a_strategy_without_the_hook_keeps_the_bare_context(self) -> None:
        from spectramr.pipelines.training.validation.visual_capture import visual_capture_inputs

        x, y, context = visual_capture_inputs(SimpleNamespace(), self._X, self._Y, self._batch())
        assert x is self._X and y is self._Y
        assert context["use_dc"] is False and context["measured_kspace"] is None
        assert context["input"] is self._X and context["target"] is self._Y
        assert context["field_strength_target"].item() == 7.0

    def test_the_m4raw_contrast_spelling_reaches_the_context(self) -> None:
        """A contrast-conditioned forward raises at capture without the M4Raw ``contrast_idx``."""
        from spectramr.pipelines.training.validation.visual_capture import visual_capture_inputs

        batch = {**self._batch(), "contrast_idx": torch.tensor([2])}
        _, _, context = visual_capture_inputs(SimpleNamespace(), self._X, self._Y, batch)
        assert context["contrast_idx"].tolist() == [2]

    def test_the_acquisition_prompt_reaches_the_context(self) -> None:
        """universal_reconstruction's backbone raises at capture without the scan's metadata."""
        from spectramr.pipelines.training.validation.visual_capture import visual_capture_inputs

        meta = {"TR": [2750.0], "TE": [27.0], "FA": [90.0], "B0": [2.89]}
        batch = {**self._batch(), "acquisition_metadata": meta}
        _, _, context = visual_capture_inputs(SimpleNamespace(), self._X, self._Y, batch)
        assert context["acquisition_metadata"] is meta

    def test_a_hook_returning_none_keeps_the_bare_context(self) -> None:
        from spectramr.pipelines.training.validation.visual_capture import visual_capture_inputs

        strategy = SimpleNamespace(validation_batch_context=lambda *_: None)
        _, _, context = visual_capture_inputs(strategy, self._X, self._Y, self._batch())
        assert set(context) == {"use_dc", "measured_kspace", "input", "target", "field_strength_target"}

    def test_the_bare_context_renders_on_the_prepared_tensors(self) -> None:
        from spectramr.pipelines.training.validation.visual_capture import visual_capture_inputs

        px, py = torch.randn(2, 2, 4, 4), torch.randn(2, 2, 4, 4)
        strategy = SimpleNamespace(_prepare_validation_data=lambda *_: (px, py, None))
        x, y, context = visual_capture_inputs(strategy, self._X, self._Y, self._batch())
        assert x is px and y is py and context["input"] is px and context["target"] is py

    def test_the_hook_context_is_used_on_the_graded_tensors(self) -> None:
        """Preparing would fold a multi-coil input and misalign it from the hook's maps."""
        from spectramr.pipelines.training.validation.visual_capture import visual_capture_inputs

        measured, own_input = torch.randn(1, 8, 4, 4), torch.randn(1, 2, 4, 4)
        seen: list = []

        def hook(input_batch, target_batch, batch):
            seen.append((input_batch, target_batch, batch))
            return {"mask": torch.ones(1, 1, 4, 4), "measured_kspace": measured, "input": own_input}

        def prepare(*_):
            raise AssertionError("a strategy with a batch context must render on the graded tensors")

        batch = self._batch()
        strategy = SimpleNamespace(validation_batch_context=hook, _prepare_validation_data=prepare)
        x, y, context = visual_capture_inputs(strategy, self._X, self._Y, batch)
        assert seen == [(self._X, self._Y, batch)] and x is self._X and y is self._Y
        assert context["measured_kspace"] is measured and "mask" in context
        assert context["input"] is own_input, "the loop's input must not overwrite the hook's"
        assert context["target"] is self._Y and "field_strength_target" in context


class TestOutputSanityEscalation:
    """The validation-output degeneracy guard wired into ``_run_validation``.

    Companion to :class:`TestVisualCaptureMissEscalation`: that one catches a run
    that saves NO images, this one catches a run that saves images of nothing.
    Eight arms of the 2026-07 MRIxFields2026 cohort shipped ``success: True``
    with unusable pictures — full-frame speckle, white-out, or a dead black
    frame — because SSIM/PSNR grade agreement with the reference and never ask
    whether the prediction renders air as air (pitfall #20).
    """

    def test_limit_matches_the_visual_capture_convention(self) -> None:
        from spectramr.pipelines.training.validation.capture_state import (
            _OUTPUT_SANITY_MISS_LIMIT,
            _VISUAL_CAPTURE_MISS_LIMIT,
        )

        # One degenerate pass can catch a model mid-transient; a run of them cannot.
        assert 2 <= _OUTPUT_SANITY_MISS_LIMIT <= 5
        assert _OUTPUT_SANITY_MISS_LIMIT == _VISUAL_CAPTURE_MISS_LIMIT

    def test_consecutive_degenerate_passes_escalate_and_a_clean_pass_resets(
        self,
    ) -> None:
        """Pins the counter contract the escalation branch uses."""
        from types import SimpleNamespace

        from spectramr.pipelines.training.validation.capture_state import _OUTPUT_SANITY_MISS_LIMIT

        pipeline = SimpleNamespace()
        escalations = 0
        pattern = [True] * _OUTPUT_SANITY_MISS_LIMIT + [False] + [True] * _OUTPUT_SANITY_MISS_LIMIT
        for degenerate in pattern:
            if degenerate:
                bad = getattr(pipeline, "_output_sanity_misses", 0) + 1
                pipeline._output_sanity_misses = bad
                if bad == _OUTPUT_SANITY_MISS_LIMIT:
                    escalations += 1
            else:
                pipeline._output_sanity_misses = 0
        assert escalations == 2

    def test_the_guard_is_importable_from_the_pipeline_module(self) -> None:
        """The check must be reachable where validation runs, not only in tests —
        a guard that lives only in ``core/metrics`` protects nothing."""
        from spectramr.pipelines.training.validation import capture_state

        assert hasattr(capture_state, "measure_output_sanity")


# ---------------------------------------------------------------------------
# Provenance stamps the RESOLVED device (accelerated-run contract, 9b)
# ---------------------------------------------------------------------------
# ``collect_run_provenance`` is called before the environment exists, so the
# only device it can see is the REQUESTED one — the CLI's ``--device``, which is
# None unless the caller passed it. The dispatcher never does, so every cluster
# run of the ldm_two_stage_ulf_to_hf cohort wrote ``"device": null`` while
# training on a Tesla V100 (SLURM 7796517, 2026-07-25). Provenance exists to
# answer "did this run on an accelerator?"; null cannot answer it.


def _provenance_from_run(tmp_path, monkeypatch, *, requested_device):
    """Run the pipeline with an injected cpu env and return its provenance.json.

    ``device: cpu`` is declared explicitly rather than left to the schema default
    (``"cuda"``). Without it, the pipeline asks the resolver for cuda and, on any
    CPU-only host, ``AcceleratorRequiredError`` fires — the accelerated-run
    contract (9b) working exactly as designed, reported as a test failure. The
    test read ambient GPU availability instead of pinning it, so it passed on a
    GPU dev box and failed on every cluster node (#630). Declaring the documented
    CPU opt-in also puts the ``cpu_opt_in`` branch under test, which marking the
    test ``gpu`` would merely have skipped.
    """
    import json

    # ``run.device``, not a root-level ``device``: the bare scalar was renamed on
    # 2026-07-31 (``renames.py:509``) and now RAISES rather than folding, so this
    # helper -- and both device tests below it -- had been failing on a
    # ValidationError that never reached the behaviour under test.
    cfg = TrainingSettings.settings_from_dict({**_config_dict(tmp_path), "run": {"device": "cpu"}})
    env = _env(cfg)  # TrainingEnvironment.from_components(..., device="cpu")
    monkeypatch.setattr(environment, "TrainingEnvironmentDirector", lambda *a, **k: _RaiseOnBuild())
    monkeypatch.setattr(
        training_loop_mod,
        "_execute_training_loop",
        lambda *a, **k: {"success": True, "iterations_completed": 0},
    )
    ExecutionLedger.begin_run(source=str(tmp_path))  # one ledger run per pipeline call
    train_mod.run_training_pipeline(cfg, env=env, device=requested_device)

    stamps = list(tmp_path.rglob("provenance.json"))
    assert stamps, f"no provenance.json written under {tmp_path}"
    return json.loads(stamps[0].read_text())


def test_provenance_stamps_resolved_device(tmp_path, monkeypatch):
    """The regression: ``--device`` unset must NOT leave ``device: null``.

    The injected environment resolves to cpu, so that is what the record must
    carry — not the None the caller passed in.
    """
    prov = _provenance_from_run(tmp_path, monkeypatch, requested_device=None)
    assert prov["device"] is not None, "provenance still records the requested device"
    assert "cpu" in prov["device"]


def test_provenance_device_follows_env_not_request(tmp_path, monkeypatch):
    """Even a MISMATCHED request loses to the resolved device.

    Stamping the request would let a run claim ``cuda`` while executing on cpu —
    exactly the silent-degradation the contract forbids.
    """
    prov = _provenance_from_run(tmp_path, monkeypatch, requested_device="cuda")
    assert "cpu" in prov["device"], "record must follow the environment, not the ask"


def test_provenance_stamps_the_strategy_twin_only_when_there_is_one(tmp_path, monkeypatch):
    """The twin's realised levels land under ``digital_twin``; a twin-less run has no key."""
    from spectramr.infrastructure.logging import provenance as prov_mod

    bare = _provenance_from_run(tmp_path / "a", monkeypatch, requested_device=None)
    assert "digital_twin" not in bare

    seen = []
    record = {"undersampling": {"realised": 3.9}}

    def stamp(config, strategy):
        seen.append(strategy)
        return record

    monkeypatch.setattr(prov_mod, "digital_twin_provenance", stamp)
    prov = _provenance_from_run(tmp_path / "b", monkeypatch, requested_device=None)
    assert prov["digital_twin"] == record and seen and seen[0] is not None


def test_provenance_names_the_terms_val_loss_leaves_out(tmp_path, monkeypatch):
    """``val_loss`` is the objective minus ``val_loss_excludes``; the key is always present."""
    prov = _provenance_from_run(tmp_path, monkeypatch, requested_device=None)
    assert isinstance(prov["val_loss_excludes"], list)


class TestProvenanceDataCounts:
    """A count without a unit is not an answer.

    The record said ``data: {train: 768}``. The user compared it to a folder of
    1024 files and reported 25 % of the data missing. Nothing was missing:
    ``1024 files -> 384 (patient, contrast) groups -> x4 samples_per_volume =
    1536 patches -> /2 batch_size (drop_last) = 768 batches``. Four units, one
    unlabelled number.
    """

    def test_the_record_carries_units_not_a_bare_int(self, tmp_path, monkeypatch):
        """End-to-end: the artifact a run leaves behind must be self-describing."""
        prov = _provenance_from_run(tmp_path, monkeypatch, requested_device="cpu")
        data = prov["data"]
        assert set(data) == {"train", "val"}
        for split, counts in data.items():
            assert isinstance(counts, dict), f"{split} is still a bare {type(counts).__name__}"
            # the injected env is 2 samples at batch_size=1
            assert counts["batches"] == 2, counts
            assert counts["samples"] == 2, counts

    def test_data_counts_are_not_gated_on_a_model_being_built(self):
        """The parameter count needs a generator; the data counts do not.

        Both sat behind ``if provenance and generator is not None``, so the
        in-process ``env=`` entry point -- the one path that reaches here without
        building a model -- lost its data counts and the banner with them.
        "Fixed for all strategies" has to mean every entry point, so this is
        asserted structurally rather than left to the CLI path that happens to
        always have a generator.
        """
        import ast
        import textwrap

        tree = ast.parse(textwrap.dedent(pipeline_source()))

        def _guards(target: str) -> list[list[str]]:
            """One entry per assignment to *target*: its enclosing ``if`` tests.

            A list-of-lists rather than a flat list, because an assignment under
            no guard at all yields an EMPTY guard list -- and that is precisely
            the state being asserted, so it must stay distinguishable from
            "no such assignment exists".
            """
            found: list[list[str]] = []

            def walk(node, guards):
                if isinstance(node, ast.Assign) and target in ast.unparse(node):
                    found.append(list(guards))
                if isinstance(node, ast.If):
                    inner = [*guards, ast.unparse(node.test)]
                    for stmt in node.body:
                        walk(stmt, inner)
                    for stmt in node.orelse:
                        walk(stmt, guards)
                    return  # the test expression itself holds no assignments
                for child in ast.iter_child_nodes(node):
                    walk(child, guards)

            walk(tree, [])
            return found

        data_guards = _guards("provenance['data']")
        model_guards = _guards("provenance['model']")
        assert data_guards, "no provenance['data'] assignment found at all"
        assert not any("generator" in g for gs in data_guards for g in gs), (
            f"data counts are still gated on a model: {data_guards}"
        )
        assert any("generator" in g for gs in model_guards for g in gs), (
            f"the parameter count must still require a generator: {model_guards}"
        )


# ── validation-image windowing ────────────────────────────────────────────
def test_percentile_window_renders_a_sparse_image() -> None:
    """A mostly-zero image must render, not silently come out black.

    Regression for the 2026-07 exp_vf_01 run. The saved validation panels are
    masked to the anatomical object support, so most of the frame is exactly
    zero. The windowing helper took the 0.5th and 99.5th percentiles and, when
    that span collapsed, returned ``zeros`` — so ``val/predictions`` and
    ``val/targets`` were written as pure black PNGs while the run reported
    success. The run log caught it in the act::

        pred_mag range before norm:   [0.0000, 14.8116] -> after: [0.0000, 0.0000]
        target_mag range before norm: [0.0000, 92.7404] -> after: [0.0000, 0.0000]

    Emitting a black frame for a non-constant tensor is a silent fallback
    (CLAUDE.md #9): it looks like a rendered image and hides the signal.
    """
    img = torch.zeros(2, 1, 32, 32)
    img[:, :, 15:17, 15:17] = 5.0  # 0.4% of the frame carries all the signal

    out = render._percentile_window(img)

    assert out.shape == img.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
    assert float(out.max()) > 0.0, "a non-constant image must not render black"
    # the signal region is the bright one, the masked-out background stays dark
    assert float(out[:, :, 15:17, 15:17].min()) > float(out[:, :, 0, 0].max())


def test_percentile_window_keeps_black_for_a_constant_image() -> None:
    """A genuinely constant frame has no window to stretch — black is correct."""
    assert float(render._percentile_window(torch.full((1, 1, 8, 8), 3.0)).max()) == 0.0


def test_percentile_window_still_clips_outliers_on_a_dense_image() -> None:
    """The percentile window is retained where it works (DC spikes stay clipped)."""
    img = torch.rand(1, 1, 32, 32)
    img[:, :, 0, 0] = 1000.0  # single hot voxel
    out = render._percentile_window(img)
    # the bulk must still use most of the dynamic range, not be squashed to ~0
    assert float(out.median()) > 0.1


def test_percentile_window_returns_an_empty_batch_without_raising() -> None:
    """A zero-sized non-batch dim must not reach ``torch.quantile``, which rejects it."""
    out = render._percentile_window(torch.zeros(2, 0, 8, 8))
    assert out.shape == (2, 0, 8, 8) and out.dtype == torch.float32


# ---------------------------------------------------------------------------
# resolved_config.json carries the DELTA, not just the final state (_ledger)
# ---------------------------------------------------------------------------
# The artifact always recorded what the run resolved TO. It never recorded what
# the declaration became on the way there, so a key the schema dropped left no
# trace anywhere: `min_center_fraction` went missing under extra="ignore" and the
# declared 32x rung realised 12.2x with every artifact reporting success
# (#534/#550).


def _resolved_config_from_run(tmp_path, monkeypatch, *, extra_config=None):
    """Run the real pipeline and return the parsed resolved_config.json."""
    import json

    from spectramr.core.execution_ledger import ExecutionLedger

    raw = _config_dict(tmp_path)
    if extra_config:
        raw.update(extra_config)

    ExecutionLedger.begin_run(source="test")
    cfg = TrainingSettings.settings_from_dict(raw)
    env = _env(cfg)
    monkeypatch.setattr(environment, "TrainingEnvironmentDirector", lambda *a, **k: _RaiseOnBuild())
    monkeypatch.setattr(
        training_loop_mod,
        "_execute_training_loop",
        lambda *a, **k: {"success": True, "iterations_completed": 0},
    )
    train_mod.run_training_pipeline(cfg, env=env, device="cpu")

    stamps = list(tmp_path.rglob("resolved_config.json"))
    assert stamps, f"no resolved_config.json written under {tmp_path}"
    return json.loads(stamps[0].read_text())


def test_resolved_config_carries_a_ledger_block(tmp_path, monkeypatch):
    """The run must declare that it recorded, so silence is provable."""
    payload = _resolved_config_from_run(tmp_path, monkeypatch)

    assert "_ledger" in payload, "the run left no record of its substitutions"
    ledger = payload["_ledger"]
    assert ledger["write_status"] == "ok"
    assert ledger["schema_version"] == 2, "v2 added the per-key `defaults` list"
    assert "substitutions" in ledger
    assert ledger["defaults_injected"] > 0, "a real config resolves defaults"
    # The count must stay derived from the list, not accumulated beside it.
    assert ledger["defaults_injected"] == len(ledger["defaults"])


def test_ledger_block_records_a_dropped_key_at_its_dotted_path(tmp_path, monkeypatch):
    """DEFECT: the #550 mechanism must be visible in the run's own artifact."""
    payload = _resolved_config_from_run(
        tmp_path,
        monkeypatch,
        extra_config={"undersampling": {"center_fraction": 0.08, "profile_memory": True}},
    )

    dropped = [
        s for s in payload["_ledger"]["substitutions"] if s["class_id"] == "extra_ignore_dropped"
    ]
    assert [s["path"] for s in dropped] == ["undersampling.profile_memory"]
    assert dropped[0]["requested"] is True
    assert dropped[0]["severity"] == "error"


def test_clean_config_records_no_dropped_key(tmp_path, monkeypatch):
    """CONTROL: proves the artifact is not simply always reporting drops."""
    payload = _resolved_config_from_run(tmp_path, monkeypatch)

    dropped = [
        s for s in payload["_ledger"]["substitutions"] if s["class_id"] == "extra_ignore_dropped"
    ]
    assert dropped == [], f"clean config reported drops: {[s['path'] for s in dropped]}"


def test_ledger_persists_the_otherwise_discarded_health_report(tmp_path, monkeypatch):
    """``validate_config_health`` runs every run and its report was thrown away.

    It already classifies findings under ``category="silent_fallback"``, so
    dropping it meant a run's own fallback findings vanished as it started.
    """
    payload = _resolved_config_from_run(tmp_path, monkeypatch)

    assert payload["_ledger"]["health_report"] is not None, (
        "the health report is computed on every run and must now survive it"
    )
    assert "passed" in payload["_ledger"]["health_report"]


def test_existing_readers_still_parse_the_enhanced_artifact(tmp_path, monkeypatch):
    """``_ledger`` is additive: cohort_ablation reads metadata.* as raw scalars.

    An inline per-key annotation would have broken every existing consumer.
    """
    from spectramr.infrastructure.reporting.cohort_ablation import _read_resolved_config

    payload = _resolved_config_from_run(tmp_path, monkeypatch)
    stamps = list(tmp_path.rglob("resolved_config.json"))
    reread = _read_resolved_config(stamps[0].parent)

    assert reread, "the canonical reader could not parse the enhanced artifact"
    for key in payload:
        if key != "_ledger":
            assert key in reread, f"top-level key {key!r} was lost"


class TestParallelProvenanceStamp:
    """The config says what was ASKED for; only the runtime knows what was BUILT.

    Every plugin already computed this record during ``adopt`` and it was
    thrown away, so an FSDP run and a single-process run produced byte-identical
    provenance -- and the one question a multi-GPU run's record has to answer
    ("did this actually shard?") had no answer on disk.
    """

    @staticmethod
    def _source():
        return pipeline_source()

    def test_the_resolved_runtime_is_stamped(self):
        source = self._source()
        assert 'provenance["parallel"]' in source

    def test_it_is_stamped_beside_the_resolved_device(self):
        """Same reason, same place: both are facts only the built pipeline has,
        and the record is assembled before the pipeline exists."""
        source = self._source()
        assert source.index('provenance["device"]') < source.index('provenance["parallel"]')

    def test_it_falls_back_to_the_strategy_name(self):
        """A plugin returning an empty provenance dict must still record WHICH
        strategy ran, or the stamp is indistinguishable from absent."""
        assert 'getattr(parallel_runtime, "strategy", None)' in self._source()


def test_train_resolves_target_size_from_patch_size_only() -> None:
    """`_resize_to_target`'s `elif hasattr(data_cfg, "image_size")` branch was
    doubly dead: the field is undeclared on an extra="ignore" block, and
    `migrate_legacy_sizes` already folds img_size/target_size/image_size into
    `patch_size`. Redeclaring it would resurrect the spelling the migration
    exists to retire."""
    import ast
    import inspect

    from spectramr.config.schemas.data import DataConfigSchema, DataSamplingConfigSchema
    from spectramr.pipelines import training as train

    assert "image_size" not in DataConfigSchema.model_fields
    assert "image_size" not in DataSamplingConfigSchema.model_fields
    # The canonical key the migration folds into is still there.
    assert "patch_size" in DataSamplingConfigSchema.model_fields

    # AST, not a substring: the removal left an explanatory comment that quotes
    # the old `hasattr(data_cfg, "image_size")` probe verbatim, and a grep-based
    # assertion matches its own documentation.
    tree = ast.parse(inspect.getsource(train))
    probes = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and n.value == "image_size"]
    assert not probes, (
        "`image_size` is referenced as a live string in pipelines/train.py at "
        f"lines {[n.lineno for n in probes]} — the branch was supposed to go, "
        "and re-adding the key would resurrect the spelling migrate_legacy_sizes "
        "exists to retire."
    )


# ---------------------------------------------------------------------------
# final_metrics.json `best` block: one direction resolver, no fallback guess.
#
# `_column_higher_is_better` used to re-implement the SSOT lookup by scanning
# METRIC_HIGHER_IS_BETTER for the longest entry appearing as a raw character
# SUBSTRING — so `mad` matched inside `made`. Below it sat a 6-substring fallback
# (`psnr`/`ssim`/`accuracy`/`dice`/`f1`/`iou`) that fired exactly where the SSOT
# had declined to resolve, i.e. where nothing justified a flip to maximize.
# ---------------------------------------------------------------------------


class TestBestColumnDirectionUsesTheSSOT:
    @pytest.mark.parametrize(
        ("column", "expected"),
        [
            ("val_psnr", True),
            ("val_lpips", False),
            ("val_robust_mri_psnr_2x", True),
            ("g_total_loss", False),
            ("ssim_loss", False),  # a loss, not the SSIM metric
        ],
    )
    def test_declared_columns_resolve(self, column, expected):
        from spectramr.pipelines.training.best_metrics import _column_higher_is_better

        assert _column_higher_is_better(column) is expected

    def test_raw_substring_false_positive_is_gone(self):
        """`train_made_up` used to resolve via `mad` inside `made`.

        The SSOT matches whole underscore-delimited token runs, so an invented
        column now returns None instead of borrowing MAD's direction.
        """
        from spectramr.pipelines.training.best_metrics import _column_higher_is_better

        assert _column_higher_is_better("train_made_up") is None

    @pytest.mark.parametrize("column", ["lr", "grad_norm"])
    def test_non_metric_columns_are_undeclared(self, column):
        from spectramr.pipelines.training.best_metrics import _column_higher_is_better

        assert _column_higher_is_better(column) is None


class TestSummariseBestMetricsFromCsv:
    @staticmethod
    def _write(tmp_path, rows):
        import csv

        path = tmp_path / "training_metrics.csv"
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        return path

    def test_metric_takes_max_and_loss_takes_min(self, tmp_path):
        from spectramr.pipelines.training.best_metrics import _summarise_best_metrics_from_csv

        path = self._write(
            tmp_path,
            [
                {"iteration": 10, "epoch": 1, "val_psnr": 20.0, "g_total_loss": 5.0},
                {"iteration": 20, "epoch": 1, "val_psnr": 30.0, "g_total_loss": 2.0},
            ],
        )
        best = _summarise_best_metrics_from_csv(str(path), final_iteration=20)
        assert best["val_psnr_best"] == pytest.approx(30.0)
        assert best["g_total_loss_best"] == pytest.approx(2.0)

    def test_a_loss_named_after_a_metric_is_still_minimized(self, tmp_path):
        """The regression: `ssim_loss_best` reported the WORST (max) loss."""
        from spectramr.pipelines.training.best_metrics import _summarise_best_metrics_from_csv

        path = self._write(
            tmp_path,
            [
                {"iteration": 10, "epoch": 1, "ssim_loss": 0.9},
                {"iteration": 20, "epoch": 1, "ssim_loss": 0.1},
            ],
        )
        best = _summarise_best_metrics_from_csv(str(path), final_iteration=20)
        assert best["ssim_loss_best"] == pytest.approx(0.1)

    def test_undeclared_columns_get_no_best_rather_than_a_guess(self, tmp_path):
        """A 'best grad_norm' is not a quantity; omitting it beats inventing it."""
        from spectramr.pipelines.training.best_metrics import _summarise_best_metrics_from_csv

        path = self._write(
            tmp_path,
            [
                {"iteration": 10, "epoch": 1, "val_psnr": 20.0, "grad_norm": 3.0},
                {"iteration": 20, "epoch": 1, "val_psnr": 30.0, "grad_norm": 1.0},
            ],
        )
        best = _summarise_best_metrics_from_csv(str(path), final_iteration=20)
        assert "val_psnr_best" in best
        assert "grad_norm_best" not in best


# ---------------------------------------------------------------------------
# #481: validation numbers never reached the surfaces a triager reads.
#
# `training_metrics.csv` DECLARED val_* columns and left every one empty; the real
# numbers sat in a separate `validation_metrics.csv` that nothing aggregated. So
# `final_metrics.best` carried only train_* keys and `run_summary.best_metrics`
# was null — on runs where validation ran and produced val_psnr ~6 dB against
# train_psnr ~30 dB. The metric was computed; the surface never showed it.
# ---------------------------------------------------------------------------


class TestValidationCsvDerivation:
    def test_name_swap_keeps_a_suffixed_pair_together(self):
        from spectramr.infrastructure.training.validation_rows import validation_csv_for

        got = validation_csv_for("/runs/a/logs/training_metrics_gan.csv")
        assert got.name == "validation_metrics_gan.csv"
        assert got.parent.as_posix() == "/runs/a/logs"

    def test_falls_back_to_a_sibling_when_the_name_does_not_match(self):
        from spectramr.infrastructure.training.validation_rows import validation_csv_for

        got = validation_csv_for("/runs/a/logs/curve.csv")
        assert got.as_posix() == "/runs/a/logs/validation_metrics.csv"

    def test_the_writer_uses_the_rule_infrastructure_readers_import(self):
        """One owner: the validation stages reuse the rule, it does not keep a copy (#2478)."""
        assert validation_summary.validation_csv_for is validation_rows.validation_csv_for
        assert validation_setup.validation_batches_csv_for is validation_rows.validation_batches_csv_for


class TestBestFoldsBothCsvs:
    @staticmethod
    def _write(path, fieldnames, rows):
        import csv

        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)

    def _make_pair(self, tmp_path):
        """Reproduce #481's shape: declared-but-empty val_* + a real val CSV."""
        from spectramr.infrastructure.training.validation_rows import validation_csv_for

        train = tmp_path / "training_metrics.csv"
        self._write(
            train,
            ["iteration", "epoch", "g_total_loss", "train_psnr", "val_psnr"],
            [
                {
                    "iteration": 100,
                    "epoch": 1,
                    "g_total_loss": 0.5,
                    "train_psnr": 28.0,
                    "val_psnr": "",
                },
                {
                    "iteration": 200,
                    "epoch": 1,
                    "g_total_loss": 0.3,
                    "train_psnr": 30.1,
                    "val_psnr": "",
                },
            ],
        )
        self._write(
            validation_csv_for(train),
            ["iteration", "epoch", "val_psnr", "val_ssim"],
            [
                {"iteration": 100, "epoch": 1, "val_psnr": 6.2, "val_ssim": 0.01},
                {"iteration": 200, "epoch": 1, "val_psnr": 6.8, "val_ssim": 0.03},
            ],
        )
        return train

    def test_val_metrics_reach_the_best_block(self, tmp_path):
        from spectramr.pipelines.training.best_metrics import _summarise_best_metrics_from_csv

        best = _summarise_best_metrics_from_csv(str(self._make_pair(tmp_path)), final_iteration=200)
        # The alarming number a triager needs to see, previously invisible.
        assert best["val_psnr_best"] == pytest.approx(6.8)
        assert best["val_ssim_best"] == pytest.approx(0.03)
        # ...alongside the training numbers, which must not regress.
        assert best["train_psnr_best"] == pytest.approx(30.1)
        assert best["g_total_loss_best"] == pytest.approx(0.3)

    def test_empty_declared_val_columns_do_not_shadow_the_real_ones(self, tmp_path):
        """The training CSV's `val_psnr` column is all empty strings.

        If those were folded as values the key would be absent or wrong; the real
        value has to come from the validation CSV.
        """
        from spectramr.pipelines.training.best_metrics import _summarise_best_metrics_from_csv

        best = _summarise_best_metrics_from_csv(str(self._make_pair(tmp_path)), final_iteration=200)
        assert best["val_psnr_best"] == pytest.approx(6.8)

    def test_a_missing_validation_csv_is_not_an_error(self, tmp_path):
        """Validation-disabled arms must still get their training bests."""
        from spectramr.pipelines.training.best_metrics import _summarise_best_metrics_from_csv

        train = tmp_path / "training_metrics.csv"
        self._write(
            train,
            ["iteration", "epoch", "g_total_loss"],
            [{"iteration": 10, "epoch": 1, "g_total_loss": 0.9}],
        )
        best = _summarise_best_metrics_from_csv(str(train), final_iteration=10)
        assert best == {"g_total_loss_best": pytest.approx(0.9)}

    def test_the_run_window_is_applied_to_the_validation_csv_too(self, tmp_path):
        """#586's window must not be bypassed by the second file."""
        from spectramr.infrastructure.training.validation_rows import validation_csv_for
        from spectramr.pipelines.training.best_metrics import _summarise_best_metrics_from_csv

        train = tmp_path / "training_metrics.csv"
        self._write(
            train,
            ["iteration", "epoch", "train_psnr"],
            [{"iteration": 100, "epoch": 1, "train_psnr": 20.0}],
        )
        self._write(
            validation_csv_for(train),
            ["iteration", "epoch", "val_psnr"],
            [
                {"iteration": 100, "epoch": 1, "val_psnr": 25.0},
                # A later run's row appended to the same file.
                {"iteration": 900, "epoch": 9, "val_psnr": 99.0},
            ],
        )
        best = _summarise_best_metrics_from_csv(str(train), final_iteration=100)
        assert best["val_psnr_best"] == pytest.approx(25.0), (
            "a row beyond this run's final iteration leaked into best"
        )


class TestReportingHasOneEntryPoint:
    """``generate_report`` is the only end-of-training report path now.

    It used to be two, arranged backwards: ``MetricsReportGenerator`` ran from
    ``training_loop`` on EVERY run with no config gate at all, while the
    canonical ``generate_report`` sat behind ``reporting.enabled``, which
    defaults False. So the legacy generator always ran and the SSOT pipeline
    almost never did.
    """

    @staticmethod
    def _logger():
        from types import SimpleNamespace

        seen: list[tuple[str, tuple]] = []
        return seen, SimpleNamespace(
            info=lambda *a: seen.append(("info", a)),
            warning=lambda *a: seen.append(("warning", a)),
            debug=lambda *a: seen.append(("debug", a)),
        )

    def test_an_unconfigured_run_gets_the_tables_only_floor(self, tmp_path, monkeypatch):
        from types import SimpleNamespace


        calls: list[dict] = []
        monkeypatch.setattr(
            "spectramr.infrastructure.reporting.generate_report",
            lambda run_dir, **kw: (
                calls.append({"run_dir": run_dir, **kw})
                or {"tables": {"tab_run_summary": {"csv": tmp_path / "x.csv"}}}
            ),
        )
        _, logger_ = self._logger()
        run_hook.maybe_run_reporting(
            SimpleNamespace(reporting=None), run_dir=tmp_path, logger_=logger_
        )

        assert len(calls) == 1, "the floor did not run for an unconfigured arm"
        kw = calls[0]
        assert kw["figures"] == [], "the floor must emit no figures"
        assert kw["tables_"] == ["tab_run_summary"]
        assert kw["html_report"] is False and kw["interactive"] is False

    def test_reporting_disabled_still_gets_the_floor(self, tmp_path, monkeypatch):
        """`enabled: false` means "no figures", not "no artifacts at all"."""
        from types import SimpleNamespace


        calls: list[dict] = []
        monkeypatch.setattr(
            "spectramr.infrastructure.reporting.generate_report",
            lambda run_dir, **kw: calls.append(kw) or {"tables": {}},
        )
        _, logger_ = self._logger()
        run_hook.maybe_run_reporting(
            SimpleNamespace(reporting=SimpleNamespace(enabled=False)),
            run_dir=tmp_path,
            logger_=logger_,
        )
        assert len(calls) == 1 and calls[0]["figures"] == []

    def test_the_floor_never_raises_into_the_training_wrapup(self, tmp_path, monkeypatch):
        """A report failure must not fail a finished run."""
        from types import SimpleNamespace


        def _boom(*a, **k):
            raise RuntimeError("plotter exploded")

        monkeypatch.setattr("spectramr.infrastructure.reporting.generate_report", _boom)
        seen, logger_ = self._logger()
        run_hook.maybe_run_reporting(
            SimpleNamespace(reporting=None), run_dir=tmp_path, logger_=logger_
        )
        assert any(lvl == "warning" for lvl, _ in seen)

    def test_the_legacy_report_generators_are_gone(self):
        """``generate_report`` is the one report entry point; the ungated legacy
        generators it replaced are deleted rather than kept beside it."""
        import importlib.util

        for mod in ("metrics_report_generator", "advanced_reporting", "_training_curves"):
            name = f"spectramr.infrastructure.reporting.{mod}"
            assert importlib.util.find_spec(name) is None, f"{name} is back"


class TestAnAllNaNValidationRowFailsTheRun:
    """#181, the half `val_count == 0` cannot catch.

    That guard covers "every batch raised". This covers the case that gets
    through it: batches SUCCEED, so `val_count > 0` and nothing looks wrong,
    but every metric they produced is NaN.

    The state is unrecoverable rather than merely uninformative — a NaN monitor
    disarms `save_best` (gated on `math.isfinite`) and freezes `wait_count` in
    `EarlyStoppingService.update`, so the run trains to its full budget and
    exits 0 with no best checkpoint. That is the #178 outcome reached
    through a value.
    """

    @staticmethod
    def _guard_source() -> str:
        import re

        from tests.fixtures.pipeline_source import function_source

        src = function_source("summarise_validation")
        start = re.search(r'EVERY "\n\s+f"metric is non-finite', src).start()
        return src[max(0, start - 1600) : start + 900]

    def test_the_guard_raises(self):
        assert "raise RuntimeError" in self._guard_source()

    def test_it_fires_only_when_every_metric_is_non_finite(self):
        """One finite metric is enough to keep the run alive — individual NaNs
        are a per-metric matter the outcome contract already handles."""
        block = self._guard_source()
        assert "not any(" in block and "math.isfinite" in block

    def test_it_ignores_non_numeric_entries(self):
        """`avg_metrics` can carry non-numeric values; `math.isfinite` would
        raise on them and turn a diagnostic into a crash inside a crash."""
        block = self._guard_source()
        assert "isinstance(v, (int, float))" in block

    def test_an_empty_metrics_dict_does_not_raise(self):
        """`not any(...)` over an empty dict is True. Guarding on `_numeric`
        being non-empty keeps "measured nothing" distinct from "measured only
        NaN" — a strategy that emits no scalar metrics is not this defect."""
        block = self._guard_source()
        assert "if _numeric and not any(" in block

    def test_the_message_points_at_the_likely_cause(self):
        """An operator needs the next action, not just the verdict."""
        block = self._guard_source()
        assert "data_range" in block
        assert "NOT APPLICABLE" in block


class TestRunSummaryRecordsWhereCheckpointsWent:
    """#503, #1972: the summary names the directory the saves actually wrote.

    Every training-loop save writes ``<run_dir>/checkpoints``. The summary used
    to report ``checkpoint.checkpoint_dir`` instead, which no save reads: on the
    227 arms that inherit ``./checkpoints`` it pointed at the launch CWD and
    warned that checkpoints were missing or outside the run.
    """

    def test_the_reported_dir_is_where_the_saves_land_not_the_declared_key(
        self, tmp_path, monkeypatch, caplog
    ):
        """Planted: the default ``./checkpoints`` under the launch CWD, files in the run."""
        import json
        import logging
        from types import SimpleNamespace


        monkeypatch.chdir(tmp_path)
        run_dir = tmp_path / "experiments" / "results" / "arm"
        ck = run_dir / "checkpoints"
        ck.mkdir(parents=True)
        (ck / "step_00000002.safetensors").write_bytes(b"x" * 5)
        config = SimpleNamespace(
            metadata=SimpleNamespace(name="arm", author=None),
            logging=SimpleNamespace(identity=SimpleNamespace(run=None)),
            training=SimpleNamespace(strategy_class="S", training_mode="reconstruction"),
            model=SimpleNamespace(model_type="unet"),
            checkpoint=SimpleNamespace(enabled=True),
        )
        with caplog.at_level(logging.WARNING):
            run_summary._emit_run_summary(
                config,
                run_dir=run_dir,
                result={"success": True},
                seed=0,
                logger_=logging.getLogger(__name__),
            )
        out = json.loads((run_dir / "run_summary.json").read_text())["checkpoints"]
        assert out["dir"] == str(ck.resolve())
        assert [f["name"] for f in out["files"]] == ["step_00000002.safetensors"]
        assert out["total_bytes"] == 5
        assert "OUTSIDE the run directory" not in caplog.text
        assert "No checkpoint files found" not in caplog.text
        assert "no checkpoint file is in" not in caplog.text

    def test_files_present_are_listed_with_sizes(self, tmp_path):
        from spectramr.pipelines.training.pipeline.run_summary import _checkpoint_summary

        ck = tmp_path / "checkpoints"
        ck.mkdir()
        (ck / "best.pth").write_bytes(b"x" * 11)
        (ck / "notes.txt").write_text("not a checkpoint")
        (ck / "checkpoint_best.pt").write_bytes(b"x" * 7)

        out = _checkpoint_summary(tmp_path)

        assert [f["name"] for f in out["files"]] == ["best.pth"]
        assert out["total_bytes"] == 11

    def test_an_absent_dir_reports_its_path_and_no_files(self, tmp_path):
        from spectramr.pipelines.training.pipeline.run_summary import _checkpoint_summary

        out = _checkpoint_summary(tmp_path)
        assert out["dir"] == str((tmp_path / "checkpoints").resolve())
        assert out["files"] == []

    def test_it_never_raises(self, tmp_path, monkeypatch):
        """A footer diagnostic must not cost a finished run its summary."""
        from pathlib import Path

        from spectramr.pipelines.training.pipeline.run_summary import _checkpoint_summary

        def _explode(self, *a, **k):
            raise OSError("network filesystem stat failed")

        monkeypatch.setattr(Path, "resolve", _explode)
        out = _checkpoint_summary(tmp_path)
        assert out["dir"] is None

    def test_the_summary_carries_the_block(self):
        """Anti-vacuity: the helper is useless if nothing stamps it."""
        import inspect


        src = inspect.getsource(run_summary._emit_run_summary)
        assert '"checkpoints": _checkpoint_summary(run_dir)' in src


# ---------------------------------------------------------------------------
# _write_hparams (2026-08-12)
#
# The helper read ``optimization.precision.use_amp`` -- a field retired by the
# optimization-block decomposition (``RENAMES``: ``optimization.use_amp`` ->
# ``optimization.precision.enabled``). Nothing exercised it against a resolved
# config, so the AttributeError only surfaced on the cluster, where it killed
# the run twice: the success-path call raised, the handler logged "Critical
# Training Error", and the handler's own call raised the same error uncaught.
#
# These resolve a REAL ``TrainingSettings`` rather than a stub namespace --
# a stub answers to any attribute name and would have passed on the broken
# spelling.
# ---------------------------------------------------------------------------


class _RecordingWriter:
    """Stands in for ``TensorBoardWriter`` -- records the stamped dict."""

    def __init__(self) -> None:
        self.captured: dict | None = None

    def hparams(self, hparams: dict) -> None:
        self.captured = hparams


class TestWriteHparams:
    @staticmethod
    def _config(tmp_path, **overrides):
        cfg = _config_dict(tmp_path)
        for key, value in overrides.items():
            cfg[key] = {**cfg.get(key, {}), **value} if isinstance(value, dict) else value
        return TrainingSettings.settings_from_dict(cfg)

    def test_it_stamps_the_ablation_axes_off_a_real_config(self, tmp_path):
        """The regression: every path here must resolve on a real settings object."""
        writer = _RecordingWriter()
        run_artifacts._write_hparams(writer, self._config(tmp_path))

        assert writer.captured is not None, (
            "nothing was stamped -- a read raised and was swallowed by the "
            "soft-fail guard, which is the `precision.use_amp` bug returning"
        )
        assert set(writer.captured) >= {
            "model_type",
            "training_mode",
            "learning_rate",
            "optimizer",
            "batch_size",
            "amp",
            "grad_accum",
        }
        assert writer.captured["model_type"] == "unet"

    def test_float32_dtype_records_amp_as_off(self, tmp_path):
        """``enabled: true`` + ``dtype: float32`` is AMP OFF -- the third state.

        Reading ``precision.enabled`` alone would record True and mislabel the
        run in the HParams view, which exists to make confounds visible.
        """
        writer = _RecordingWriter()
        cfg = self._config(
            tmp_path,
            optimization={"precision": {"enabled": True, "dtype": "float32"}},
        )
        run_artifacts._write_hparams(writer, cfg)

        assert writer.captured["amp"] is False

    def test_bfloat16_records_amp_as_on(self, tmp_path):
        writer = _RecordingWriter()
        cfg = self._config(
            tmp_path,
            optimization={"precision": {"enabled": True, "dtype": "bfloat16"}},
        )
        run_artifacts._write_hparams(writer, cfg)

        assert writer.captured["amp"] is True

    def test_baseline_metadata_reaches_the_dashboard(self, tmp_path):
        """``metadata`` is a dict, so the old ``getattr`` always returned None."""
        writer = _RecordingWriter()
        cfg = self._config(tmp_path, metadata={"baseline": "exp_11_control"})
        run_artifacts._write_hparams(writer, cfg)

        assert writer.captured["baseline"] == "exp_11_control"

    def test_it_never_raises(self, tmp_path, caplog):
        """A diagnostics stamp must not end a run, nor clobber a real error.

        It is called from ``run_training_pipeline``'s ``except`` handler as
        well as from its success path.
        """
        writer = _RecordingWriter()

        class _Explodes:
            @property
            def optimization(self):
                raise RuntimeError("resolved config went away")

        with caplog.at_level("WARNING"):
            run_artifacts._write_hparams(writer, _Explodes())

        assert writer.captured is None
        assert "HParams stamp failed" in caplog.text

    def test_both_call_sites_are_guarded(self):
        """Anti-vacuity: the soft-fail only matters if these are the callers."""

        src = pipeline_source()
        assert src.count("_write_hparams(tb_writer, config)") == 2


class TestFatalHealthChecksAbortBeforeBootstrap:
    """A terminal pre-flight failure must not build the training environment.

    ``check_deepspeed_extra_installed`` reported, verbatim, that the run "would
    fail after building the whole training environment" -- and the pipeline then
    built it, because only the literal name ``domain_alignment`` aborted and
    every other error-severity check fell through to a one-line warning. On a
    cluster node that meant data validation, device resolution and environment
    construction all ran before the import error the checker had already found.
    """

    @staticmethod
    def _report(check_name: str, severity: str = "error"):
        from spectramr.infrastructure.validation.config_health_checker import (
            HealthCheckReport,
            HealthCheckResult,
        )

        return HealthCheckReport(
            results=[
                HealthCheckResult(
                    False,
                    check_name,
                    f"{check_name} failed",
                    severity,
                    fix_hint="pip install -e '.[deepspeed]'",
                )
            ]
        )

    def _run(self, monkeypatch, tmp_path, check_name: str, severity: str = "error"):
        """Drive the pipeline to the health gate, recording whether it got past it."""
        reached = []
        monkeypatch.setattr(
            seeding, "validate_config_health", lambda *a, **k: self._report(check_name, severity)
        )
        monkeypatch.setattr(
            bootstrap_phase.bootstrap,
            "build_container",
            lambda *a, **k: reached.append(True) or _stop(),
        )
        cfg = TrainingSettings.settings_from_dict(_config_dict(tmp_path))
        try:
            result = train_mod.run_training_pipeline(cfg, device="cpu")
        except _ReachedBootstrapError:
            result = {"success": None, "error": ""}
        return result, reached

    def test_deepspeed_extra_missing_aborts_before_the_container_is_built(
        self, monkeypatch, tmp_path
    ):
        result, reached = self._run(monkeypatch, tmp_path, "deepspeed_extra_installed")

        assert reached == [], (
            "the pipeline built the training environment after a fatal pre-flight "
            "failure -- the exact waste the check exists to prevent"
        )
        assert result["success"] is False

    def test_the_abort_carries_the_fix_hint(self, monkeypatch, tmp_path):
        """A cluster user reads the returned error, not only the log.

        Without the hint the abort says what is wrong and not what to type,
        which is the difference between a 10-second fix and a support round-trip.
        """
        result, _ = self._run(monkeypatch, tmp_path, "deepspeed_extra_installed")

        assert "pip install -e '.[deepspeed]'" in result["error"]

    def test_domain_alignment_still_aborts(self, monkeypatch, tmp_path):
        """Regression guard: the pre-existing fail-fast must survive the move
        from a hardcoded name to the declared set."""
        result, reached = self._run(monkeypatch, tmp_path, "domain_alignment")

        assert reached == []
        assert result["success"] is False
        assert "domain_alignment" in result["error"]

    def test_an_unrouted_context_metric_aborts_through_the_real_checker(self, monkeypatch, tmp_path):
        """End to end: the real report on an arm scoring ``qvcr`` (needs ``noise_cov``)."""
        reached = []
        monkeypatch.setattr(
            bootstrap_phase.bootstrap, "build_container", lambda *a, **k: reached.append(True) or _stop()
        )
        raw = _config_dict(tmp_path)
        raw["validation"] = {"scoring": {"compute": ["psnr", "qvcr"]}}
        result = train_mod.run_training_pipeline(
            TrainingSettings.settings_from_dict(raw), device="cpu"
        )

        assert reached == []
        assert result["success"] is False
        assert "context_metrics_routed" in result["error"] and "qvcr" in result["error"]

        raw["validation"] = {"scoring": {"compute": ["psnr"]}}
        with pytest.raises(_ReachedBootstrapError):
            train_mod.run_training_pipeline(TrainingSettings.settings_from_dict(raw), device="cpu")
        assert reached == [True], "the routed twin must pass the gate"

    def test_a_non_fatal_error_still_warns_and_continues(self, monkeypatch, tmp_path):
        """The other ~150 error checks are NOT promoted.

        This is the whole safety argument for the change: only checks whose
        failure makes the run impossible abort, so nothing that trains today
        stops training.
        """
        _result, reached = self._run(monkeypatch, tmp_path, "deepspeed_topology_coherent")

        assert reached == [True], (
            "a non-fatal error-severity check aborted the run -- the gate has "
            "become a blanket refusal"
        )


class _ReachedBootstrapError(Exception):
    """Sentinel: the pipeline reached bootstrap, which these tests treat as the
    observable 'did not fail fast'. Raised so the test never builds a container."""


def _stop():
    raise _ReachedBootstrapError


# ---------------------------------------------------------------------------
# Issue #1124: the two seeding calls, and why their ORDER is the whole fix.
#
# Stage 0 seeds every rank identically so weight init agrees (FSDP shards from
# rank 0's parameters; strategy-owned aux modules built at stage 7 are never
# broadcast). The rank-offset re-seed must therefore land after construction —
# but before stage 9, because checkpoint resume restores saved per-rank RNG
# state and a later re-seed would discard the resumed stream. The window is
# closed on both sides, so a move in either direction is a real regression and
# neither end can be exercised without a live process group.
# ---------------------------------------------------------------------------


class TestSeedRankOffsetOrdering:
    @staticmethod
    def _source() -> str:
        return pipeline_source()

    def test_the_step_zero_seeding_passes_no_rank(self) -> None:
        """Rank-offsetting before model construction diverges initial weights
        across ranks — the failure this ordering exists to prevent."""
        import ast
        import textwrap

        tree = ast.parse(textwrap.dedent(pipeline_source()))
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "seed_libraries"
        ]
        plans = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "from_settings"
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "SeedPlan"
        ]
        assert len(calls) == 2 and len(plans) == 2, (
            f"expected exactly 2 seed_libraries calls and 2 seed plans, found "
            f"{[c.lineno for c in calls]} and {[p.lineno for p in plans]} — the "
            "shared-weights/per-rank-data split depends on there being exactly one of each."
        )

        first, second = sorted(plans, key=lambda c: c.lineno)
        assert len(first.args) == 1 and not first.keywords, (
            f"the stage-0 seed plan at line {first.lineno} carries a data rank; it seeds "
            "before the model is built and would diverge weight init across ranks."
        )
        assert len(second.args) == 2, (
            f"the post-construction seed plan at line {second.lineno} must carry the data "
            "rank — without it every rank draws identical augmentations."
        )
        phases = [c.args[1].value for c in sorted(calls, key=lambda c: c.lineno)]
        assert phases == ["init", "data"], phases

    def test_the_rank_offset_seeding_sits_between_construction_and_resume(
        self,
    ) -> None:
        src = self._source()
        offset_call = src.index("_data_rank = resolve_data_rank(config)")
        strategy_setup = src.index("# 7. Strategy setup")
        resume = src.index("# 9. Resume from Checkpoint")

        assert strategy_setup < offset_call, (
            "the rank-offset re-seed moved BEFORE stage 7 — strategy-owned "
            "modules built there are not broadcast, so their weights would "
            "diverge across ranks."
        )
        assert offset_call < resume, (
            "the rank-offset re-seed moved AFTER stage 9 — resume restores "
            "the saved RNG state (core.rng_state, applied by "
            "checkpointing.resume) and a "
            "later re-seed throws the resumed stream away."
        )

    def test_both_seeding_calls_use_the_same_determinism_resolver(self) -> None:
        """Two different determinism values would let the cuDNN flags flap
        mid-build. Both plans read ``training.deterministic`` through ``SeedPlan.from_settings``."""
        src = self._source()
        assert src.count("SeedPlan.from_settings(config") == 2
        assert src.count("**resolved_fp32_precision(config)") == 2


# ---------------------------------------------------------------------------
# W6: the runtime parallel record must be MERGED, the per-rank collective must
# stay outside every rank-divergent guard, and the write must be rank-gated.
#
# These are source-level because `run_training_pipeline` builds a whole training
# environment; but they are not mirrors of the implementation -- the merge test
# EXECUTES the real merge expression, and the placement test walks the real AST
# rather than matching a comment.
# ---------------------------------------------------------------------------


def _train_ast():
    """Parse `run_training_pipeline`'s source."""
    import ast
    import textwrap


    return ast.parse(textwrap.dedent(pipeline_source()))


def _ancestors(tree, target):
    """Every AST node on the path from `tree` to `target`, root-first."""
    import ast

    path = []

    def walk(node, trail):
        if node is target:
            path.extend(trail)
            return True
        return any(walk(child, [*trail, node]) for child in ast.iter_child_nodes(node))

    walk(tree, [])
    return path


class TestTheRuntimeParallelRecordIsMergedNotReplaced:
    """`train.py` overwrote `provenance["parallel"]` with the plugin's thin
    record, discarding the `rank`, `local_rank`, `launcher`, `initialized`,
    `backend` and declared device/node counts that `parallel_provenance` had
    already resolved -- i.e. exactly the fields that answer "why does this say
    1 GPU when I asked for 4".
    """

    @staticmethod
    def _merge_expression():
        """The real merge, lifted from source by AST."""
        import ast

        tree = _train_ast()
        hits = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            # `ast.unparse` normalises string literals to single quotes, so
            # the source's `provenance["parallel"]` round-trips as this.
            and ast.unparse(node.targets[0]) == "provenance['parallel']"
        ]
        assert len(hits) == 1, (
            f"expected one assignment to provenance['parallel'], found {len(hits)}"
        )
        return ast.unparse(hits[0].value)

    def test_the_base_record_survives_the_merge(self):
        """Evaluate the shipped expression: base-only keys must still be there."""
        expr = self._merge_expression()
        namespace = {
            "provenance": {
                "parallel": {
                    "rank": 3,
                    "local_rank": 1,
                    "launcher": "torchrun",
                    "initialized": True,
                    "backend": "nccl",
                    "declared_num_devices": 4,
                    "strategy": "ddp",
                }
            },
            "_plugin_record": {"strategy": "deepspeed", "zero_stage": 2},
        }
        merged = eval(expr, namespace)
        for key in (
            "rank",
            "local_rank",
            "launcher",
            "initialized",
            "backend",
            "declared_num_devices",
        ):
            assert key in merged, f"{key} was discarded by the merge"

    def test_the_plugin_wins_a_collision(self):
        """Where both speak, the RUNTIME is the authority: the plugin observed
        what was actually built, the base record only what the env implied."""
        expr = self._merge_expression()
        namespace = {
            "provenance": {"parallel": {"strategy": "ddp", "backend": "nccl"}},
            "_plugin_record": {"strategy": "deepspeed"},
        }
        merged = eval(expr, namespace)
        assert merged["strategy"] == "deepspeed"

    def test_it_is_not_vacuously_a_passthrough(self):
        """Anti-vacuity: a merge that ignored the plugin would satisfy the first
        test trivially."""
        expr = self._merge_expression()
        namespace = {
            "provenance": {"parallel": {"strategy": "ddp"}},
            "_plugin_record": {"zero_stage": 3},
        }
        merged = eval(expr, namespace)
        assert merged.get("zero_stage") == 3


class TestThePerRankGatherCannotDeadlock:
    """`all_gather_object` is a collective: every rank must reach it or the job
    hangs forever. That makes its PLACEMENT load-bearing, and placement is
    exactly what a future edit can silently break -- so it is pinned here.
    """

    @staticmethod
    def _gather_call():
        import ast

        tree = _train_ast()
        hits = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "rank_device_inventory"
        ]
        assert len(hits) == 1, f"expected one gather call, found {len(hits)}"
        return tree, hits[0]

    def test_it_is_not_nested_in_a_rank_conditional(self):
        """Gating a collective on rank 0 is a guaranteed hang: ranks 1..N-1 never
        arrive and rank 0 waits for them."""
        import ast

        tree, call = self._gather_call()
        for node in _ancestors(tree, call):
            if isinstance(node, ast.If):
                test_src = ast.unparse(node.test)
                assert "rank" not in test_src.lower(), (
                    "the per-rank device gather is nested inside a rank-dependent "
                    f"conditional (`if {test_src}`). It is a COLLECTIVE -- every "
                    "rank must reach it or the job deadlocks."
                )

    def test_it_is_not_nested_in_a_provenance_truthiness_check(self):
        """`collect_run_provenance` fail-opens per rank, so `provenance` can be
        `{}` on one rank and populated on another. Guarding the collective on it
        makes reachability rank-dependent by accident."""
        import ast

        tree, call = self._gather_call()
        for node in _ancestors(tree, call):
            if isinstance(node, ast.If):
                assert ast.unparse(node.test).strip() != "provenance", (
                    "the gather is guarded on `if provenance:`, which is not "
                    "uniform across ranks (provenance capture fail-opens)"
                )

    def test_it_runs_before_the_pipeline_build(self):
        """The build's `except` returns early on a failing rank, so anything
        after it is unreachable on that rank while the others block."""


        source = pipeline_source()
        assert source.index("rank_device_inventory") < source.index(
            "Training pipeline build failed"
        ), (
            "the gather moved past the build's failure path; a build error on "
            "one rank would deadlock the rest"
        )


class TestOnlyRankZeroWritesTheCanonicalArtifacts:
    """`run_dir` is rank-INVARIANT -- it comes from `config.training.output_dir`
    on a frozen config, not a per-rank timestamp. So under DDP every rank wrote
    the same `provenance.json` and `resolved_config.json`: last-writer-wins, and
    the surviving record is an arbitrary rank's view of the run.
    """

    @staticmethod
    def _source():


        return pipeline_source()

    def test_the_resolved_config_write_is_rank_gated(self):
        source = self._source()
        assert 'if hasattr(config, "model_dump") and _is_rank_zero:' in source

    def test_non_zero_ranks_write_their_own_provenance_file(self):
        """Not silently dropped: the per-rank `local_rank`/`device` facts exist
        nowhere else, and discarding them would make the new inventory
        unverifiable."""
        source = self._source()
        assert 'f"provenance_rank{_resolved_rank}.json"' in source

    def test_the_naming_rank_is_the_global_rank_not_the_data_rank(self):
        """One file per process: tensor peers share a data rank, so naming by it
        would have them overwrite each other's provenance."""
        source = self._source()
        assert "_resolved_rank = resolve_global_rank(config)" in source
        assert "_data_rank = resolve_data_rank(config)" in source

    def test_the_id_named_copy_is_rank_gated_too(self):
        """#1299's ``provenance_run_<run_id>.json`` needs the same gate.

        Ungated it has two failure modes and no good one. Ranks that AGREE on
        ``run_id`` all write one path -- last-writer-wins, under a name that
        reads as the run's own record, which is the very thing this class
        exists to prevent. Ranks that DISAGREE are worse: ``run_id`` is
        ``<slug>-<YYYYmmdd_HHMMSS>-<sha>`` built from each rank's own
        ``datetime.now()``, and ``collect_run_provenance`` fail-opens per rank,
        so two ranks straddling a second boundary mint different ids and one
        run scatters N files each claiming to be its record.

        Asserted on the AST, not the source text: the check is about which
        NAME the write uses being chosen by rank, and that must survive a
        reformat of the conditional.
        """
        import ast

        tree = _train_ast()
        gated = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            if not any(isinstance(t, ast.Name) and t.id == "_id_name" for t in node.targets):
                continue
            # The value must CHOOSE by rank, not be a single f-string.
            assert isinstance(node.value, ast.IfExp), (
                "_id_name is not a conditional -- the id-named provenance copy "
                "writes one path on every rank"
            )
            names = {n.id for n in ast.walk(node.value.test) if isinstance(n, ast.Name)}
            gated.append(names)

        assert gated, "no _id_name assignment found -- the id-named copy moved or vanished"
        assert any("_is_rank_zero" in names for names in gated), gated

    def test_the_two_provenance_names_cannot_collide_across_ranks(self):
        """Both writes must differentiate by rank, or one overwrites the other.

        Pins the pair rather than each alone: the canonical name was already
        gated when the id-named one was added ungated beside it, so a test that
        only ever checked one of them would have stayed green through exactly
        that regression.
        """
        source = self._source()
        assert 'f"provenance_rank{_resolved_rank}.json"' in source

        _head, sep, tail = source.partition("_id_name")
        assert sep, "no _id_name in the pipeline -- the id-named copy moved or vanished"
        assert "_resolved_rank" in tail[:400], (
            "the id-named copy does not mention _resolved_rank anywhere near "
            "its construction -- non-zero ranks cannot be writing distinct paths"
        )


class TestTheLogDestinationIsStamped:
    """W10. `logging.sinks.dir` wins over the run dir (correct per 3b), so the
    log routinely sits outside the run it describes. provenance.json is the one
    artifact that can bridge the two, and it recorded nothing.

    Asserted on the AST rather than by running the pipeline: the stamp sits in
    `run_training_pipeline`, which needs a built container, a dataset and a
    strategy before it reaches this line.
    """

    def _stamp(self):
        import ast

        tree = _train_ast()
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "provenance"
                and isinstance(node.slice, ast.Constant)
                and node.slice.value == "logging"
            ):
                return tree, node
        raise AssertionError("train.py never assigns provenance['logging']")

    def _record_keys(self, tree) -> set[str]:
        """Constant keys reaching the log record, from the dict literal and from
        any later `record[...] = ...` assignment."""
        import ast

        keys: set[str] = set()
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.AnnAssign | ast.Assign) and isinstance(
                getattr(node, "value", None), ast.Dict
            ):
                targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
                for tgt in targets:
                    if isinstance(tgt, ast.Name) and "log" in tgt.id.lower():
                        names.add(tgt.id)
                        keys |= {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if (
                        isinstance(tgt, ast.Subscript)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id in names
                        and isinstance(tgt.slice, ast.Constant)
                    ):
                        keys.add(tgt.slice.value)
        return keys

    def test_provenance_carries_the_log_record(self):
        _, stamp = self._stamp()
        assert stamp is not None

    def test_it_records_the_resolved_path_beside_the_declared_dir(self):
        """Declared beside applied, per non-negotiable 14: the divergence between
        `sinks.dir` and where the file actually opened IS the finding, and a
        record holding only one half cannot express it."""
        tree, _ = self._stamp()
        keys = self._record_keys(tree)
        assert "resolved_path" in keys, f"no resolved path in the record: {keys}"
        assert "declared_sinks_dir" in keys, (
            f"the declared logging.sinks.dir is not recorded beside it: {keys}"
        )

    def test_it_records_who_decided_the_log_level(self):
        """The level is stamped with its source (cli/env/config/default), not as a bare number,
        so a run launched with ``--log-level`` is distinguishable from one that read the YAML."""
        tree, _ = self._stamp()
        assert "level" in self._record_keys(tree), "the resolved log level is not recorded"

    def test_it_records_the_distributed_and_writing_policy(self):
        """Which ranks log, which stream, and the resolved progress mode are stamped, so a
        run read off a SLURM file can say why its ``.err`` was empty or full."""
        tree, _ = self._stamp()
        assert "policy" in self._record_keys(tree), "the logging policy is not recorded"

    def test_a_relocation_is_recorded_as_incomplete_not_omitted(self):
        """Pitfall #16: what cannot be delivered is declared, never dropped. A
        log moved to a temp dir is gone after teardown, so a bare path would read
        as a log that exists."""
        tree, _ = self._stamp()
        keys = self._record_keys(tree)
        assert "relocated_from" in keys, f"a relocation is not recorded: {keys}"
        assert "incomplete" in keys, f"a relocated log is not flagged incomplete: {keys}"

    def test_it_reads_the_service_attributes_rather_than_guessing_a_path(self):
        """Reconstructing `sinks.dir + name` would report the path the service
        INTENDED, which is exactly the value that survives relocation unchanged
        -- the failure this stamp exists to make visible."""
        import ast

        tree, _ = self._stamp()
        attrs = {
            node.args[1].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
        }
        assert "resolved_log_path" in attrs
        assert "log_dir_relocated_from" in attrs

    def test_the_stamp_is_not_rank_gated(self):
        """Every rank's log matters when only rank 0's is named, so the stamp
        sits outside the `_is_rank_zero` write gate -- a per-rank provenance file
        then names that rank's own log."""
        import ast

        tree, stamp = self._stamp()
        for ancestor in _ancestors(tree, stamp):
            if isinstance(ancestor, ast.If):
                test_src = ast.unparse(ancestor.test)
                assert "rank" not in test_src.lower(), (
                    "the log stamp is inside a rank-gated branch "
                    f"(`if {test_src}`), so non-zero ranks record no log path"
                )


# ---------------------------------------------------------------------------
# validation-interval reachability (`validation_can_fire` / `epoch_validation_can_fire`)
# ---------------------------------------------------------------------------
#
# `validation.schedule.interval_steps` was the only interval knob in the loop
# with NEITHER a budget guard NOR an unconditional first/last-iteration force:
# `logging.intervals.log` and `metrics.train_metric_interval` have both. So an
# interval above the run's budget produced ZERO validation events in silence --
# no early stopping, no best checkpoint, exit 0 reporting success.
#
# The oracle below is deliberately a re-implementation of the loop's own two
# gate expressions rather than a table of expected answers: what has to hold is
# that the predicate agrees with the gate it claims to model, on every shape.


def _simulate_validation_events(
    *,
    max_iterations: int,
    eval_interval: int,
    eval_on_epoch: bool = False,
    eval_interval_epochs: int = 1,
    train_loader_len: int = 1,
    has_train_loader: bool = False,
) -> list[int]:
    """Replay the loop's real validation gates and return the firing iterations.

    Transcribed from ``_execute_training_loop``: the loop runs
    ``range(first_iteration, max_iterations + 1)``, sets
    ``epoch = iteration // train_loader_len``, fires on
    ``iteration % eval_interval == 0``, and additively on
    ``_is_epoch_boundary(...) and epoch % eval_interval_epochs == 0``.
    """
    events = []
    for iteration in range(1, max_iterations + 1):
        epoch = iteration // train_loader_len
        fires = iteration % eval_interval == 0
        is_epoch_end = has_train_loader and iteration % train_loader_len == 0
        if eval_on_epoch and is_epoch_end and epoch % eval_interval_epochs == 0:
            fires = True
        if fires:
            events.append(iteration)
    return events


class TestValidationCanFire:
    """The predicate must agree with the loop's own gates, not with a table."""

    @pytest.mark.parametrize(
        ("max_iterations", "eval_interval"),
        [
            (30000, 5000),  # the arm as declared -- 6 events
            (5000, 5000),  # the override that was actually run -- 1 event, last iteration
            (5000, 1),
            (10, 10),
            (10, 3),
        ],
    )
    def test_reachable_intervals_are_reported_reachable(self, max_iterations, eval_interval):
        assert _simulate_validation_events(
            max_iterations=max_iterations, eval_interval=eval_interval
        )
        assert gates.validation_can_fire(
            eval_interval=eval_interval, max_iterations=max_iterations
        )

    @pytest.mark.parametrize(
        ("max_iterations", "eval_interval"),
        [
            (4000, 5000),  # the silent regime: one notch below the observed override
            (40, 5000),  # the budget the sibling guards' comments were measured at
            (1, 2),
            (999, 1000),
        ],
    )
    def test_unreachable_intervals_are_reported_unreachable(self, max_iterations, eval_interval):
        assert (
            _simulate_validation_events(max_iterations=max_iterations, eval_interval=eval_interval)
            == []
        )
        assert not gates.validation_can_fire(
            eval_interval=eval_interval, max_iterations=max_iterations
        )

    def test_the_boundary_is_interval_equals_budget_not_interval_exceeds_it(self):
        """A `<` predicate would have missed the run this was found on.

        The two siblings test `max_iterations < interval`. For validation that
        is off by one case: `interval == max_iterations` still fires (once, on
        the final iteration), and `interval == max_iterations + 1` is the first
        value that never fires. Pinning both sides stops a future edit from
        sliding the comparison.
        """
        assert gates.validation_can_fire(eval_interval=5000, max_iterations=5000)
        assert not gates.validation_can_fire(eval_interval=5001, max_iterations=5000)

    def test_epoch_mode_rescues_an_unreachable_step_interval(self):
        """`on_epoch` adds events, so it can make an over-budget interval moot."""
        shape = {
            "max_iterations": 100,
            "eval_interval": 5000,
            "eval_on_epoch": True,
            "eval_interval_epochs": 1,
            "train_loader_len": 10,
            "has_train_loader": True,
        }
        assert _simulate_validation_events(**shape) == [10 * k for k in range(1, 11)]
        assert gates.validation_can_fire(**shape)

    def test_epoch_mode_does_not_rescue_when_one_epoch_exceeds_the_budget(self):
        """A train loader longer than the whole budget has no boundary in it."""
        shape = {
            "max_iterations": 100,
            "eval_interval": 5000,
            "eval_on_epoch": True,
            "eval_interval_epochs": 1,
            "train_loader_len": 512,
            "has_train_loader": True,
        }
        assert _simulate_validation_events(**shape) == []
        assert not gates.validation_can_fire(**shape)

    def test_interval_epochs_pushes_the_first_epoch_event_out(self):
        """`interval_epochs=N` means the first epoch-gated event is at N*len.

        `epoch % interval_epochs == 0` is satisfied first at epoch N (epoch 0
        is iteration 0, which the loop never visits), so a budget under
        `N * train_loader_len` sees nothing.
        """
        shape = {
            "max_iterations": 25,
            "eval_interval": 5000,
            "eval_on_epoch": True,
            "eval_interval_epochs": 3,
            "train_loader_len": 10,
            "has_train_loader": True,
        }
        assert _simulate_validation_events(**shape) == []
        assert not gates.validation_can_fire(**shape)

        wider = {**shape, "max_iterations": 30}
        assert _simulate_validation_events(**wider) == [30]
        assert gates.validation_can_fire(**wider)

    def test_a_missing_train_loader_is_not_a_perpetual_epoch_boundary(self):
        """Same trap `_is_epoch_boundary` documents: `train_loader_len` falls
        back to 1 when the loader is absent, and `iteration % 1 == 0` is always
        True -- so without the `has_train_loader` guard every step would read as
        an epoch boundary and the guard would never fire."""
        assert not gates.validation_can_fire(
            eval_interval=5000,
            max_iterations=100,
            eval_on_epoch=True,
            train_loader_len=1,
            has_train_loader=False,
        )

    def test_agreement_with_the_simulated_gate_across_a_grid(self):
        """Exhaustive agreement over small shapes -- the real anti-regression net."""
        for max_iterations in range(1, 18):
            for eval_interval in range(1, 20):
                for train_loader_len in (1, 3, 5, 16):
                    for eval_interval_epochs in (1, 2, 3):
                        for eval_on_epoch in (False, True):
                            for has_train_loader in (False, True):
                                shape = {
                                    "max_iterations": max_iterations,
                                    "eval_interval": eval_interval,
                                    "eval_on_epoch": eval_on_epoch,
                                    "eval_interval_epochs": eval_interval_epochs,
                                    "train_loader_len": train_loader_len,
                                    "has_train_loader": has_train_loader,
                                }
                                assert gates.validation_can_fire(**shape) == bool(
                                    _simulate_validation_events(**shape)
                                ), shape


class TestEpochValidationCanFire:
    """The epoch half, split out because the caller needs it on its own."""

    def test_it_is_false_whenever_on_epoch_is_off(self):
        assert not gates.epoch_validation_can_fire(
            max_iterations=10_000,
            eval_on_epoch=False,
            train_loader_len=1,
            has_train_loader=True,
        )

    def test_it_matches_the_epoch_half_of_the_simulated_gate(self):
        for max_iterations in (1, 7, 20, 33):
            for train_loader_len in (1, 4, 10, 64):
                for eval_interval_epochs in (1, 2, 5):
                    for has_train_loader in (False, True):
                        shape = {
                            "max_iterations": max_iterations,
                            "eval_on_epoch": True,
                            "eval_interval_epochs": eval_interval_epochs,
                            "train_loader_len": train_loader_len,
                            "has_train_loader": has_train_loader,
                        }
                        # `eval_interval` above the budget isolates the epoch gate.
                        simulated = _simulate_validation_events(
                            eval_interval=max_iterations + 1, **shape
                        )
                        assert gates.epoch_validation_can_fire(**shape) == bool(simulated), (
                            shape
                        )


class TestTheResumeCarriesTheParallelRuntime:
    """The runtime selects the checkpoint adapter. Without it a ZeRO run's optimizer
    partitions in the tag directory are never read, and the resume still reports
    success. A literal ``None`` would satisfy a name-only check, so it is refused."""

    def test_the_resume_is_given_the_parallel_runtime(self):
        import ast

        calls = [
            node
            for node in ast.walk(_train_ast())
            if isinstance(node, ast.Call)
            and (
                (isinstance(node.func, ast.Name) and node.func.id == "resume_checkpoint")
                or (isinstance(node.func, ast.Attribute) and node.func.attr == "resume")
            )
        ]
        assert calls, "no resume call found in run_training_pipeline"
        for call in calls:
            arg = {k.arg: k.value for k in call.keywords}["parallel"]
            assert not (isinstance(arg, ast.Constant) and arg.value is None)
            assert "parallel" in ast.unparse(arg)


# ---------------------------------------------------------------------------
# Issue #1347 — the epoch metric is a SAMPLE-weighted mean.
#
# ``val_accum`` was divided by ``val_count``, a count of BATCHES. With
# ``drop_last=False`` a short final batch then weighed exactly as much as a full
# one, and every metric that is a per-sample mean came out at the wrong value
# whenever the val set did not divide evenly by the batch size.
#
# These drive the real ``_run_validation``; the strategy returns a metric that
# differs per batch so an unweighted mean is distinguishable from a weighted one.
# ---------------------------------------------------------------------------


def _val_pipeline(batches):
    from types import SimpleNamespace as NS

    from spectramr.config.schemas.model import ModelConfigSchema
    from tests.utils.config_block_stub import block_stub
    from tests.utils.data_config_stub import DataConfigStub

    logging_cfg = block_stub(
        "logging",
        log_validation_images=False,
        save_validation_images=False,
        validation_image_interval=1,
        max_images_per_batch=4,
        log_input_images=False,
        log_difference_images=True,
    )
    cfg = NS(
        validation=block_stub(
            "validation",
            num_validation_batches=len(batches),
            num_samples=None,
            effective_val_batch_size=1,
        ),
        logging=logging_cfg,
        data=DataConfigStub(patch_size=(8, 8)),
        model=ModelConfigSchema(spatial_dims=2),
        metrics=NS(null_space_monitor=None, compute=[]),  # what the pass reads
    )
    return NS(
        ema=None,
        device=torch.device("cpu"),
        config=cfg,
        data_loaders={"val": batches},
        generator=nn.Identity(),
        models={"generator": nn.Identity()},
    ), logging_cfg


class _PerBatchValueStrategy:
    """Returns ``score`` = the batch's own sample count, so the epoch mean is
    readable: a batch-weighted mean of [5, 5, 5, 5, 4] is 4.8, a sample-weighted
    one is (4*25 + 16)/24 = 4.833..."""

    def __init__(self, logging_cfg):
        from types import SimpleNamespace as NS

        self.config = NS(logging=logging_cfg)

    def validation_step(self, input_batch, target_batch, batch_idx=0):
        return {"score": float(input_batch.shape[0])}

    def finalize_validation(self) -> dict:
        return {}


def test_validation_epoch_mean_weights_a_short_final_batch_by_its_size():
    """24 samples as 4x5 + 1x4. Batch-weighted gives 4.8; sample-weighted 4.8333."""
    sizes = [5, 5, 5, 5, 4]
    batches = [{"input": torch.randn(n, 1, 8, 8), "target": torch.randn(n, 1, 8, 8)} for n in sizes]
    pipeline, logging_cfg = _val_pipeline(batches)
    metrics = validation_run._run_validation(
        pipeline,
        _PerBatchValueStrategy(logging_cfg),
        iteration=1,
        epoch=0,
        logging_service=None,
    )
    expected = sum(n * n for n in sizes) / sum(sizes)
    assert metrics["score"] == pytest.approx(expected, abs=1e-6)
    assert metrics["score"] != pytest.approx(sum(sizes) / len(sizes), abs=1e-6)


def test_validation_epoch_mean_is_unchanged_when_every_batch_is_full():
    """The weighting must be a no-op on an evenly-divided val set -- otherwise
    the fix would restate numbers it has no business restating."""
    batches = [
        {"input": torch.randn(4, 1, 8, 8), "target": torch.randn(4, 1, 8, 8)} for _ in range(3)
    ]
    pipeline, logging_cfg = _val_pipeline(batches)
    metrics = validation_run._run_validation(
        pipeline,
        _PerBatchValueStrategy(logging_cfg),
        iteration=1,
        epoch=0,
        logging_service=None,
    )
    assert metrics["score"] == pytest.approx(4.0, abs=1e-6)


def test_validation_batch_sample_count_reads_the_target_first():
    """The target is the tensor every full-reference metric graded against."""
    from spectramr.data.batch_types import TrainingBatch

    assert (
        aggregation._validation_batch_sample_count(
            None, torch.randn(2, 1, 4, 4), torch.randn(7, 1, 4, 4)
        )
        == 7
    )
    # Falls back to the input when there is no target...
    assert aggregation._validation_batch_sample_count(None, torch.randn(3, 1, 4, 4), None) == 3
    # ...then to the container.
    batch = TrainingBatch(input=torch.randn(5, 1, 4, 4), target=torch.randn(5, 1, 4, 4))
    assert aggregation._validation_batch_sample_count(batch, None, None) == 5
    six = {"input": torch.randn(6, 1, 4, 4)}
    assert aggregation._validation_batch_sample_count(six, None, None) == 6


def test_validation_batch_sample_count_reports_rather_than_guesses():
    """An unsizeable batch returns None. The caller weights it as one sample and
    warns once -- a silent mix of weight-1 and weight-N batches would re-create
    the defect the weighting exists to remove."""
    assert aggregation._validation_batch_sample_count(object(), None, None) is None
    assert aggregation._validation_batch_sample_count({}, None, None) is None


def test_an_unsizeable_batch_is_reported_not_silently_weighted(caplog):
    """Drive the real loop with a batch carrying no tensor and read the warning."""
    import logging as _logging

    class _NoTensorStrategy(_PerBatchValueStrategy):
        def validation_step(self, batch, batch_idx=0):
            return {"score": 1.0}

    # A dict with no tensor behind input and target: the feed passes it, and nothing sizes it.
    batches = [{"input": None, "target": None}]
    pipeline, logging_cfg = _val_pipeline(batches)
    with caplog.at_level(_logging.WARNING, logger="spectramr.pipelines.train"):
        validation_run._run_validation(
            pipeline,
            _NoTensorStrategy(logging_cfg),
            iteration=1,
            epoch=0,
            logging_service=None,
        )
    messages = [r.getMessage() for r in caplog.records]
    assert any("weighted as a single sample" in m for m in messages), messages


class _RaisesOnBatchStrategy(_PerBatchValueStrategy):
    """Raises on the batch indices in ``fail``, the way a per-sample reverse-loop
    refusal surfaces from ``validation_step``."""

    def __init__(self, logging_cfg, fail):
        super().__init__(logging_cfg)
        self.fail = set(fail)

    def validation_step(self, input_batch, target_batch, batch_idx=0):
        if batch_idx in self.fail:
            raise ValueError("planted per-batch refusal")
        return super().validation_step(input_batch, target_batch, batch_idx=batch_idx)


def _three_batches():
    return [{"input": torch.randn(2, 1, 8, 8), "target": torch.randn(2, 1, 8, 8)} for _ in range(3)]


def test_one_failed_validation_batch_fails_the_run_with_its_traceback():
    """One of three batches raises: selecting on the other two would bias the metric, so it raises."""
    pipeline, logging_cfg = _val_pipeline(_three_batches())
    with pytest.raises(RuntimeError, match=r"lost 1 of 3 batch\(es\)") as raised:
        validation_run._run_validation(
            pipeline,
            _RaisesOnBatchStrategy(logging_cfg, fail={1}),
            iteration=1,
            epoch=0,
            logging_service=None,
        )
    assert "planted per-batch refusal" in str(raised.value)


def test_a_clean_validation_reports_zero_failed_batches():
    """Present at 0, so a clean row is distinguishable from one that never counted."""
    pipeline, logging_cfg = _val_pipeline(_three_batches())
    metrics = validation_run._run_validation(
        pipeline,
        _RaisesOnBatchStrategy(logging_cfg, fail=set()),
        iteration=1,
        epoch=0,
        logging_service=None,
    )
    assert metrics["val_batches_failed"] == 0.0
    assert metrics["val_batches_attempted"] == 3.0


def test_the_batch_counts_do_not_disarm_the_all_non_finite_guard():
    """The counts are finite; stamped before the #181 guard they would hide an all-NaN row."""

    class _NaNStrategy(_PerBatchValueStrategy):
        def validation_step(self, input_batch, target_batch, batch_idx=0):
            return {"score": float("nan")}

    pipeline, logging_cfg = _val_pipeline(_three_batches())
    with pytest.raises(RuntimeError, match="EVERY metric is non-finite"):
        validation_run._run_validation(
            pipeline, _NaNStrategy(logging_cfg), iteration=1, epoch=0, logging_service=None
        )


# --- #2545: per-column means that skip non-finite values -------------------


def _single_slice_batches(n):
    return [{"input": torch.randn(1, 1, 8, 8), "target": torch.randn(1, 1, 8, 8)} for _ in range(n)]


class _ScriptedStrategy(_PerBatchValueStrategy):
    """Returns ``rows[batch_idx]``, as floats or as tensors."""

    def __init__(self, logging_cfg, rows, as_tensor=False):
        super().__init__(logging_cfg)
        self.rows = rows
        self.as_tensor = as_tensor

    def validation_step(self, input_batch, target_batch, batch_idx=0):
        row = self.rows[batch_idx]
        if self.as_tensor:
            return {k: torch.tensor(v) for k, v in row.items()}
        return dict(row)


@pytest.mark.parametrize("as_tensor", [False, True], ids=["float", "tensor"])
def test_one_nan_slice_leaves_its_column_finite_and_is_counted(as_tensor, caplog):
    import logging as _logging

    rows = [{"psnr": 30.0}, {"psnr": float("nan")}, {"psnr": 34.0}]
    pipeline, logging_cfg = _val_pipeline(_single_slice_batches(3))
    with caplog.at_level(_logging.WARNING, logger="spectramr.pipelines.train"):
        metrics = validation_run._run_validation(
            pipeline,
            _ScriptedStrategy(logging_cfg, rows, as_tensor=as_tensor),
            iteration=1,
            epoch=0,
            logging_service=None,
        )
    assert metrics["psnr"] == pytest.approx(32.0)
    assert metrics["val_samples_skipped_max"] == 1.0
    messages = [r.getMessage() for r in caplog.records]
    assert sum("left out of the mean" in m for m in messages) == 1, messages
    assert any("psnr=1" in m for m in messages), messages


def test_an_inf_is_skipped_like_a_nan():
    rows = [{"psnr": 30.0}, {"psnr": float("inf")}]
    pipeline, logging_cfg = _val_pipeline(_single_slice_batches(2))
    metrics = validation_run._run_validation(
        pipeline, _ScriptedStrategy(logging_cfg, rows), iteration=1, epoch=0, logging_service=None
    )
    assert metrics["psnr"] == pytest.approx(30.0)


def test_each_column_is_divided_by_its_own_count():
    """A key two of four batches emit is their mean, not half of it."""
    rows = [{"psnr": 30.0, "hfen": 0.2}, {"psnr": 30.0}, {"psnr": 30.0, "hfen": 0.4}, {"psnr": 30.0}]
    pipeline, logging_cfg = _val_pipeline(_single_slice_batches(4))
    metrics = validation_run._run_validation(
        pipeline, _ScriptedStrategy(logging_cfg, rows), iteration=1, epoch=0, logging_service=None
    )
    assert metrics["hfen"] == pytest.approx(0.3)
    assert metrics["psnr"] == pytest.approx(30.0)
    # Absent is not non-finite: hfen was never NaN, so nothing was skipped.
    assert metrics["val_samples_skipped_max"] == 0.0


def test_the_coverage_columns_are_not_read_as_metrics():
    """`psnr_skipped` would resolve as a psnr through the substring rule."""
    from spectramr.core.metrics.metric_directions import resolve_direction

    assert resolve_direction("val_samples_skipped_max") is None
    assert resolve_direction("val_monitor_samples_skipped") is None
    assert resolve_direction("val_monitor_coverage") is None


def _monitored(pipeline, metric):
    pipeline.config.early_stopping = SimpleNamespace(enabled=True, metric=metric)
    return pipeline


def test_an_all_nan_monitor_is_named_while_psnr_stays_finite(caplog):
    """Planted: the selector column is all NaN, psnr is finite, so the all-non-finite
    guard passes. The pass must still name the monitor."""
    import logging as _logging

    rows = [{"psnr": 30.0, "rep_bv": float("nan")} for _ in range(3)]
    pipeline, logging_cfg = _val_pipeline(_single_slice_batches(3))
    _monitored(pipeline, "val_rep_bv")
    with caplog.at_level(_logging.WARNING, logger="spectramr.pipelines.train"):
        metrics = validation_run._run_validation(
            pipeline, _ScriptedStrategy(logging_cfg, rows), iteration=1, epoch=0, logging_service=None
        )
    assert metrics["psnr"] == pytest.approx(30.0)
    assert metrics["val_monitor_samples_skipped"] == 3.0
    messages = [r.getMessage() for r in caplog.records]
    assert any(
        "early_stopping.metric 'val_rep_bv'" in m and "no finite value" in m for m in messages
    ), messages


@pytest.mark.parametrize("as_tensor", [False, True], ids=["float", "tensor"])
def test_a_monitor_with_one_nan_batch_is_not_selectable(as_tensor, caplog):
    import logging as _logging

    values = [0.5] * 14 + [float("nan")]
    rows = [{"psnr": 30.0, "rep_bv": v} for v in values]
    pipeline, logging_cfg = _val_pipeline(_single_slice_batches(15))
    _monitored(pipeline, "val_rep_bv")
    with caplog.at_level(_logging.WARNING, logger="spectramr.pipelines.train"):
        metrics = validation_run._run_validation(
            pipeline,
            _ScriptedStrategy(logging_cfg, rows, as_tensor=as_tensor),
            iteration=1,
            epoch=0,
            logging_service=None,
        )
    assert metrics["rep_bv"] != metrics["rep_bv"]  # nan
    assert metrics["val_monitor_coverage"] == pytest.approx(14 / 15)
    assert metrics["val_monitor_samples_skipped"] == 1.0
    assert metrics["psnr"] == pytest.approx(30.0)
    assert any("not selectable" in r.getMessage() for r in caplog.records)


def test_a_monitor_some_batches_never_emitted_is_not_selectable(caplog):
    """Planted: one batch reported only the partial cascade mean, so the selection
    column was averaged over two of three samples. That pass must not be ranked."""
    import logging as _logging

    rows = [
        {"psnr": 30.0, "rep_bv": 0.5},
        {"psnr": 30.0, "rep_bv_partial": 0.1},
        {"psnr": 30.0, "rep_bv": 0.7},
    ]
    pipeline, logging_cfg = _val_pipeline(_single_slice_batches(3))
    _monitored(pipeline, "val_rep_bv")
    with caplog.at_level(_logging.WARNING, logger="spectramr.pipelines.train"):
        metrics = validation_run._run_validation(
            pipeline, _ScriptedStrategy(logging_cfg, rows), iteration=1, epoch=0, logging_service=None
        )
    assert metrics["val_monitor_coverage"] == pytest.approx(2 / 3)
    assert metrics["rep_bv"] != metrics["rep_bv"]  # nan
    assert any("not selectable" in r.getMessage() for r in caplog.records)


def test_a_fully_covered_monitor_is_untouched():
    rows = [{"psnr": 30.0, "rep_bv": v} for v in (0.5, 0.7)]
    pipeline, logging_cfg = _val_pipeline(_single_slice_batches(2))
    _monitored(pipeline, "val_rep_bv")
    metrics = validation_run._run_validation(
        pipeline, _ScriptedStrategy(logging_cfg, rows), iteration=1, epoch=0, logging_service=None
    )
    assert metrics["val_monitor_coverage"] == 1.0
    assert metrics["rep_bv"] == pytest.approx(0.6)


def _run_ranks(monkeypatch, fn, per_rank_args, timeout=5.0):
    """Run ``fn`` once per simulated rank on threads joined by fake collectives.

    Each collective waits on a barrier, so a rank that skips one leaves its peers
    waiting until ``timeout`` breaks the barrier: a deadlock becomes an error.
    """
    import threading

    import torch.distributed as dist

    world = len(per_rank_args)
    barrier = threading.Barrier(world, timeout=timeout)
    local = threading.local()
    slots: dict = {}
    lock = threading.Lock()

    def _exchange(name, value):
        local.calls = getattr(local, "calls", 0) + 1
        key = (name, local.calls)
        with lock:
            slots.setdefault(key, [None] * world)[local.rank] = value
        barrier.wait()
        values = list(slots[key])
        barrier.wait()
        return values

    def all_gather_object(out, obj, group=None):
        out[:] = _exchange("gather", obj)

    def all_reduce(tensor, op=None, group=None):
        values = _exchange("reduce", tensor.clone())
        shapes = {tuple(v.shape) for v in values}
        if len(shapes) != 1:
            raise RuntimeError(f"ranks reduced different shapes: {shapes}")
        tensor.copy_(torch.stack(values).sum(dim=0))

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: world)
    monkeypatch.setattr(dist, "all_gather_object", all_gather_object)
    monkeypatch.setattr(dist, "all_reduce", all_reduce)
    monkeypatch.setattr(dist, "get_rank", lambda group=None: local.rank)

    results: list = [None] * world
    errors: list = [None] * world

    def _target(rank):
        local.rank = rank
        try:
            results[rank] = fn(*per_rank_args[rank])
        except Exception as exc:  # surfaced to the calling test
            errors[rank] = exc

    threads = [threading.Thread(target=_target, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout * 3)
    return results, errors


def test_a_rank_with_no_keys_still_joins_the_reduction(monkeypatch):
    """#1323: rank 1's batches all raised, so it holds no keys. Both ranks must
    issue the same collectives and agree on the means."""
    per_rank = [
        ({"psnr": 60.0, "ssim": 1.8}, {"psnr": 2.0, "ssim": 2.0}, {"psnr": 2.0, "ssim": 2.0}, 2, None),
        ({}, {}, {}, 0, None),
    ]
    results, errors = _run_ranks(monkeypatch, collectives._all_reduce_val_metrics, per_rank)
    assert errors == [None, None]
    assert results[0] == results[1]
    accum, finite, seen, weight = results[1]
    assert weight == 2
    assert accum == {"psnr": 60.0, "ssim": pytest.approx(1.8)}
    assert finite == {"psnr": 2.0, "ssim": 2.0}
    assert seen == {"psnr": 2.0, "ssim": 2.0}


def test_ranks_with_different_keys_reduce_the_union(monkeypatch):
    per_rank = [
        ({"psnr": 30.0}, {"psnr": 1.0}, {"psnr": 1.0}, 1, None),
        ({"hfen": torch.tensor(0.4)}, {"hfen": torch.tensor(1.0)}, {"hfen": 1.0}, 1, None),
    ]
    results, errors = _run_ranks(monkeypatch, collectives._all_reduce_val_metrics, per_rank)
    assert errors == [None, None]
    accum, finite, _seen, weight = results[0]
    assert weight == 2
    assert finite == {"hfen": 1.0, "psnr": 1.0}
    assert aggregation._finite_mean(accum["psnr"], finite["psnr"]) == pytest.approx(30.0)
    assert aggregation._finite_mean(accum["hfen"], finite["hfen"]) == pytest.approx(0.4)


def test_a_rank_whose_batches_all_raised_does_not_hang_its_peers(monkeypatch):
    """#1323 on the production path: rank 1's every batch raises. It must still
    join the collectives (not leave through the zero-successes guard), and both
    ranks must report the same global row."""

    def _validate(fail):
        pipeline, logging_cfg = _val_pipeline(_three_batches())
        return validation_run._run_validation(
            pipeline,
            _RaisesOnBatchStrategy(logging_cfg, fail=fail),
            iteration=1,
            epoch=0,
            logging_service=None,
        )

    _, errors = _run_ranks(monkeypatch, _validate, [(set(),), ({0, 1, 2},)])
    # Rank 0 validated cleanly, yet the global count is 3 of 6 failed: both ranks raise together
    # rather than one leaving through a guard while its peer waits in a collective.
    assert all(isinstance(e, RuntimeError) and "lost 3 of 6" in str(e) for e in errors), errors


def test_every_rank_raises_together_when_no_batch_succeeded_anywhere(monkeypatch):
    def _validate():
        pipeline, logging_cfg = _val_pipeline(_three_batches())
        return validation_run._run_validation(
            pipeline,
            _RaisesOnBatchStrategy(logging_cfg, fail={0, 1, 2}),
            iteration=1,
            epoch=0,
            logging_service=None,
        )

    _, errors = _run_ranks(monkeypatch, _validate, [(), ()])
    assert all(
        isinstance(e, RuntimeError) and "zero successful batches" in str(e) for e in errors
    ), errors


def test_the_rank_harness_catches_the_skipped_collective(monkeypatch):
    """Planted #1323 shape: the pre-fix reduction skipped its sums when a rank had
    no keys. The harness must report that as a broken collective, not pass."""
    import threading

    import torch.distributed as dist

    def _reduce_skipping_empty_ranks(val_accum, val_weight, device):
        count = torch.tensor([float(val_weight)])
        dist.all_reduce(count)
        keys = sorted(val_accum)
        if keys:
            sums = torch.tensor([float(val_accum[k]) for k in keys])
            dist.all_reduce(sums)
        return val_accum, count

    per_rank = [({"psnr": 30.0}, 1, None), ({}, 0, None)]
    _, errors = _run_ranks(monkeypatch, _reduce_skipping_empty_ranks, per_rank, timeout=1.0)
    assert isinstance(errors[0], threading.BrokenBarrierError)


class TestReportArtifactWritesAreRankGuardedAndOrdered:
    """#1685 -- four ranks raced on ``report_cases/``; three lost.

    ``ReportCaseRecorder.write`` and the per-case sink ran on EVERY rank
    against one shared run dir, and the reporting hook that reads them ran
    unsynchronised. Both are ordering facts about a ~700-line function, not
    values it returns, so they are pinned structurally: the AST is the only
    thing a comment cannot satisfy, and ``inspect.getsource`` substring checks
    on this file would score green on the prose that documents the fix.
    """

    @staticmethod
    def _pipeline_body():
        import ast

        tree = ast.parse(pipeline_source())
        fns = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "run_training_pipeline"
        ]
        assert len(fns) == 1
        return fns[0]

    @staticmethod
    def _calls(node):
        import ast

        out = []
        for n in ast.walk(node):
            if isinstance(n, ast.Call):
                f = n.func
                if isinstance(f, ast.Attribute):
                    out.append((n, f.attr))
                elif isinstance(f, ast.Name):
                    out.append((n, f.id))
        return out

    def test_both_artifact_writers_sit_under_the_rank_zero_guard(self):
        import ast

        fn = self._pipeline_body()
        guarded = set()
        for node in ast.walk(fn):
            if not (isinstance(node, ast.If) and isinstance(node.test, ast.Name)):
                continue
            if node.test.id != "_is_rank_zero":
                continue
            guarded.update(attr for _, attr in self._calls(node) if attr == "write")
        assert guarded == {"write"}, (
            "``_report_recorder.write`` / ``_per_case_sink.write`` must run under "
            "``if _is_rank_zero:`` -- unguarded, every rank writes the same files"
        )

    def test_no_write_call_escapes_the_guard(self):
        """The set-difference form: a THIRD writer added later must be caught.

        A test that only proves the two known calls are inside the guard stays
        green when a new sink is appended outside it.
        """
        import ast

        fn = self._pipeline_body()
        writers = {
            id(n)
            for n, attr in self._calls(fn)
            if attr == "write"
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id in {"_report_recorder", "_per_case_sink"}
        }
        assert len(writers) == 2, f"expected two artifact writers, found {len(writers)}"
        inside = set()
        for node in ast.walk(fn):
            if (
                isinstance(node, ast.If)
                and isinstance(node.test, ast.Name)
                and node.test.id == "_is_rank_zero"
            ):
                inside.update(id(n) for n, _ in self._calls(node))
        assert writers <= inside, "an artifact writer sits outside the rank-zero guard"

    def test_a_barrier_separates_the_writes_from_the_reporting_hook(self):
        """The hook READS what the guarded block WRITES.

        Without the barrier a straggler enters reporting against a run dir only
        rank 0 has finished populating -- the same ``Bad CRC-32`` symptom from
        the other direction, and one that a rank guard alone cannot fix.
        """
        fn = self._pipeline_body()
        barriers = [n.lineno for n, attr in self._calls(fn) if attr == "barrier"]
        hooks = [n.lineno for n, attr in self._calls(fn) if attr == "maybe_run_reporting"]
        assert barriers, "no ``RankUtility.barrier()`` in the training pipeline"
        assert hooks, "the reporting hook call site moved or was renamed"
        assert min(barriers) < min(hooks), (
            f"barrier at line {min(barriers)} must precede the reporting hook at line {min(hooks)}"
        )

    def test_the_barrier_is_the_existing_owner_not_a_second_one(self):
        """Non-negotiable 17. ``RankUtility.barrier`` already owns this.

        A fresh ``dist.barrier()`` here would need its own is-initialised guard
        and would be a second, differently-conditioned owner of one primitive.
        """
        import ast

        fn = self._pipeline_body()
        for node, attr in self._calls(fn):
            if attr != "barrier":
                continue
            assert isinstance(node.func, ast.Attribute)
            assert isinstance(node.func.value, ast.Name)
            assert node.func.value.id == "RankUtility", ast.dump(node.func)

    def test_rank_utility_barrier_is_a_noop_without_a_process_group(self):
        """Behavioural half: the guard must not break single-process training."""
        from spectramr.infrastructure.distributed.distributed_training import RankUtility

        RankUtility.barrier()  # must not raise


# ---------------------------------------------------------------------------
# `metadata.author` reaches the run record (2026-09-03).
#
# The field was declared on ExperimentMetadataSchema and read nowhere, which is
# what `TestReachabilityAwareConsumption::test_no_new_unreachable_reads` reports
# once the typed metadata mount makes the key visible: a key the YAMLs set whose
# only reads cannot execute. A run record that names the run but not who declared
# it answers half of the same provenance question, so the summary stamps it.
# ---------------------------------------------------------------------------


def test_the_run_summary_carries_the_declared_author(tmp_path) -> None:
    """The fires-test: an arm's `metadata.author` reaches `run_summary.json`."""
    import json
    import logging
    from types import SimpleNamespace


    config = SimpleNamespace(
        metadata=SimpleNamespace(name="an_arm", author="Adnane Gdihi"),
        logging=SimpleNamespace(identity=SimpleNamespace(run=None)),
        training=SimpleNamespace(strategy_class="S", training_mode="reconstruction"),
        model=SimpleNamespace(model_type="unet"),
    )
    run_summary._emit_run_summary(
        config,
        run_dir=tmp_path,
        result={"success": True},
        seed=42,
        logger_=logging.getLogger(__name__),
        provenance={"run_id": "r1"},
    )
    summary = json.loads((tmp_path / "run_summary.json").read_text())
    assert summary["author"] == "Adnane Gdihi"
    assert summary["run_name"] == "an_arm"


def test_the_run_summary_author_is_none_when_the_arm_declares_none(tmp_path) -> None:
    """Absent is a state to report, not one to invent."""
    import json
    import logging
    from types import SimpleNamespace


    config = SimpleNamespace(
        metadata=SimpleNamespace(name="an_arm", author=None),
        logging=SimpleNamespace(identity=SimpleNamespace(run=None)),
        training=SimpleNamespace(strategy_class="S", training_mode="reconstruction"),
        model=SimpleNamespace(model_type="unet"),
    )
    run_summary._emit_run_summary(
        config,
        run_dir=tmp_path,
        result={"success": True},
        seed=42,
        logger_=logging.getLogger(__name__),
        provenance=None,
    )
    assert json.loads((tmp_path / "run_summary.json").read_text())["author"] is None


def test_the_run_summary_stamps_the_degradation_ledger_into_io_backend(tmp_path) -> None:
    import json
    import logging
    from types import SimpleNamespace

    config = SimpleNamespace(
        metadata=SimpleNamespace(name="an_arm", author=None),
        logging=SimpleNamespace(identity=SimpleNamespace(run=None)),
        training=SimpleNamespace(strategy_class="S", training_mode="reconstruction"),
        model=SimpleNamespace(model_type="unet"),
    )
    run_summary._emit_run_summary(
        config,
        run_dir=tmp_path,
        result={"success": True},
        seed=1,
        logger_=logging.getLogger(__name__),
        provenance={"run_id": "r1", "io_backend": {}},
    )
    block = json.loads((tmp_path / "run_summary.json").read_text())["io_backend"]
    assert isinstance(block["degradation"], dict)


# ---------------------------------------------------------------------------
# `--resume`: two discovery spellings, and the difference is load-bearing.
#
# `auto` raises when the checkpoint directory is empty. That is right when you
# meant to continue a specific run, and fatal for a WALL-CLOCK CHAIN, where
# every link runs the identical command and link 1 has nothing to resume from.
# Softening `auto` to cover both would have deleted the only spelling that can
# still tell you your checkpoints went missing, so `if-present` is a second
# value rather than a change to the first.
# ---------------------------------------------------------------------------


def test_the_run_creates_its_checkpoint_dir_through_the_layout() -> None:


    src = pipeline_source()
    assert "CheckpointLayout.for_run(run_dir).ensure()" in src
    assert '(run_dir / "checkpoints").mkdir' not in src


class TestResumeDiscoveryModes:
    @staticmethod
    def _source() -> str:


        return pipeline_source()

    def test_both_spellings_are_registered(self) -> None:
        from spectramr.pipelines.training.pipeline.resume_io import _RESUME_DISCOVERY_MODES

        assert set(_RESUME_DISCOVERY_MODES) == {"auto", "if-present"}

    def test_auto_still_raises_on_an_empty_directory(self) -> None:
        """The regression that would make this feature cost more than it gave:
        a silent fresh start when you asked to continue a run."""
        src = self._source()
        raise_at = src.index("No checkpoint found in {checkpoint_dir} for auto-resume")
        guard = src[max(0, raise_at - 300) : raise_at]
        assert '_resume_mode == "auto"' in guard, (
            "the strict spelling lost its raise -- `auto` on an empty directory "
            "now starts fresh, which is indistinguishable from resuming"
        )

    def test_an_unknown_spelling_raises_rather_than_being_read_as_a_path(self) -> None:
        """`--resume if_present` (underscore) must not be treated as a filename
        that happens not to exist yet (non-negotiable 3)."""
        src = self._source()
        assert "neither an existing checkpoint" in src
        assert "elif not Path(_resume_mode).exists():" in src

    def test_the_decision_is_stamped(self) -> None:
        """provenance.json is written at stage 8, before this decision exists,
        so the resume gets its own record (non-negotiable 8)."""
        src = self._source()
        assert "_stamp_resume_record(run_dir, _resume_record" in src
        for outcome in ('"outcome": "fresh"', '"outcome": "restored"'):
            assert outcome in src

    def test_the_record_appends_so_a_chain_is_readable(self, tmp_path) -> None:
        """One entry per link; the sequence of start_iteration values is what
        shows the chain advanced rather than restarting."""
        from spectramr.pipelines.training.pipeline.resume_io import _stamp_resume_record

        _stamp_resume_record(tmp_path, {"outcome": "fresh", "start_iteration": 0})
        _stamp_resume_record(tmp_path, {"outcome": "restored", "start_iteration": 5000})
        _stamp_resume_record(tmp_path, {"outcome": "restored", "start_iteration": 9500})

        history = json.loads((tmp_path / "resume_history.json").read_text())
        assert [e["start_iteration"] for e in history] == [0, 5000, 9500]
        assert all(e["recorded_at"] for e in history)

    def test_stamping_never_takes_down_a_run(self, tmp_path) -> None:
        """A provenance hiccup must not cost a job that is ready to train."""
        from spectramr.pipelines.training.pipeline.resume_io import _stamp_resume_record

        _stamp_resume_record(tmp_path / "does" / "not" / "exist", {"outcome": "fresh"})


class TestResumeDiscoveryNamesSkippedFilesInTheRunLog:
    """A skipped pre-1.0 file must reach the run log, not only the module logger,
    which lands in the dispatch ``.err`` (#2841)."""

    @pytest.mark.parametrize("mode", ["auto", "if-present"])
    def test_a_legacy_only_dir_raises_naming_the_converter(self, tmp_path, mode) -> None:
        """An unconverted chain must not restart at step 0 (NN3): both discovery
        modes resolve through this helper, so both raise here."""
        from unittest.mock import MagicMock

        from spectramr.pipelines.training.pipeline.resume_io import _RESUME_DISCOVERY_MODES
        from spectramr.pipelines.training.pipeline.resume_io import _discover_resume_checkpoint

        assert mode in _RESUME_DISCOVERY_MODES
        ck = tmp_path / "checkpoints"
        ck.mkdir()
        (ck / "checkpoint_epoch_0003_step_002000.pt").write_bytes(b"x")
        (ck / "checkpoint_best.pt").write_bytes(b"x")

        with pytest.raises(FileNotFoundError) as info:
            _discover_resume_checkpoint(tmp_path, MagicMock())
        message = str(info.value)
        assert "checkpoint_epoch_0003_step_002000.pt" in message
        assert f"python scripts/migrations/convert_checkpoints_v1.py {tmp_path}" in message
        assert "if-present" not in message

    def test_both_modes_resolve_through_the_helper_before_branching(self) -> None:


        src = pipeline_source()
        call_at = src.index("_discover_resume_checkpoint(output_dir, logging_service)")
        assert src.rfind("if _resume_mode in _RESUME_DISCOVERY_MODES:", 0, call_at) != -1
        assert call_at < src.index('if latest is None and _resume_mode == "auto":')
        assert call_at < src.index('"outcome": "fresh"')

    def test_an_empty_dir_starts_fresh(self, tmp_path) -> None:
        from unittest.mock import MagicMock

        from spectramr.pipelines.training.pipeline.resume_io import _discover_resume_checkpoint

        (tmp_path / "checkpoints").mkdir()
        assert _discover_resume_checkpoint(tmp_path, MagicMock()) is None
        assert _discover_resume_checkpoint(tmp_path / "never_ran", MagicMock()) is None

    def test_a_pre_v1_file_is_named_with_the_converter(self, tmp_path) -> None:
        from unittest.mock import MagicMock

        from spectramr.pipelines.training.pipeline.resume_io import _discover_resume_checkpoint

        ck = tmp_path / "checkpoints"
        ck.mkdir()
        (ck / "step_00000002.pt").write_bytes(b"x")
        (ck / "checkpoint_epoch_0003_step_002000.pt").write_bytes(b"x")
        logging_service = MagicMock()

        assert _discover_resume_checkpoint(tmp_path, logging_service) == str(ck / "step_00000002.pt")
        message = logging_service.log_warning.call_args[0][0]
        assert "checkpoint_epoch_0003_step_002000.pt" in message
        assert "scripts/migrations/convert_checkpoints_v1.py" in message

    def test_an_interrupted_conversion_refuses_resume(self, tmp_path) -> None:
        """A half-published conversion's latest step may be older than the run's newest."""
        from unittest.mock import MagicMock

        from spectramr.pipelines.training.pipeline.resume_io import _discover_resume_checkpoint

        ck = tmp_path / "checkpoints"
        ck.mkdir()
        (ck / "step_00000002.pt").write_bytes(b"x")
        (ck / "checkpoint_epoch_0001_step_000004.pt").write_bytes(b"x")
        (ck / ".convert_v1.journal.json").write_text("{}")
        with pytest.raises(RuntimeError, match="partial checkpoint conversion") as info:
            _discover_resume_checkpoint(tmp_path, MagicMock())
        assert f"scripts/migrations/convert_checkpoints_v1.py {tmp_path}" in str(info.value)

    def test_a_clean_directory_writes_no_warning(self, tmp_path) -> None:
        from unittest.mock import MagicMock

        from spectramr.pipelines.training.pipeline.resume_io import _discover_resume_checkpoint

        (tmp_path / "checkpoints").mkdir()
        (tmp_path / "checkpoints" / "step_00000002.pt").write_bytes(b"x")
        logging_service = MagicMock()
        _discover_resume_checkpoint(tmp_path, logging_service)
        logging_service.log_warning.assert_not_called()

    def test_resume_auto_crosses_a_format_change(self, tmp_path) -> None:
        """Review Focus 3: the run switched pt -> safetensors between links."""
        from unittest.mock import MagicMock

        from spectramr.pipelines.training.pipeline.resume_io import _discover_resume_checkpoint

        ck = tmp_path / "checkpoints"
        ck.mkdir()
        (ck / "step_00000004.pt").write_bytes(b"x")
        (ck / "step_00000008.safetensors").write_bytes(b"x")
        assert _discover_resume_checkpoint(tmp_path, MagicMock()).endswith(
            "step_00000008.safetensors"
        )

    def test_the_resume_path_calls_it(self) -> None:
        """The helper is only delivered if stage 9 resolves through it (NN16)."""


        src = pipeline_source()
        assert "_discover_resume_checkpoint(" in src
        assert "find_latest_checkpoint" not in src


class TestAYieldedRunDoesNotClaimCompletion:
    """A yielded run is mid-training, and the artifacts a finished run emits
    would describe a model that does not exist yet. Worse, they run INSIDE the
    save margin: a report long enough to reach the wall takes the launcher down
    with it, before the requeue is ever issued."""

    @staticmethod
    def _source() -> str:


        return pipeline_source()

    def test_reporting_is_skipped(self) -> None:
        src = self._source()
        assert 'if result.get("wall_clock_yield"):' in src
        gate = src.index('if result.get("wall_clock_yield"):')
        assert "maybe_run_reporting" in src[gate : gate + 900]

    def test_the_marker_is_written_before_the_epilogue(self) -> None:
        """If Slurm kills the job during the epilogue, the marker must already
        be on disk — otherwise the run yielded and nothing ever requeues it."""
        src = self._source()
        assert src.index("_write_yield_marker(run_dir, result") < src.index("_emit_run_summary(")


# ---------------------------------------------------------------------------
# Async CUDA faults must say that their own traceback is misdirection
#
# One case per shape the classifier has to separate: each async fault it claims
# to recognise, a synchronous CUDA error it must NOT claim, and a plain Python
# error (non-negotiable 15).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "CUDA error: misaligned address",
        "CUDA error: an illegal memory access was encountered",
        "CUDA error: unspecified launch failure",
        "CUDA error: device-side assert triggered",
    ],
)
def test_async_cuda_faults_name_the_serialising_flag(message: str) -> None:
    """The operator gets CUDA_LAUNCH_BLOCKING=1 at the point of failure."""
    hint = run_artifacts._async_cuda_fault_hint(RuntimeError(message))
    assert hint is not None
    assert "CUDA_LAUNCH_BLOCKING=1" in hint


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"),
        RuntimeError("Expected all tensors to be on the same device"),
        ValueError("mask channel count 3 does not divide 8"),
    ],
    ids=["oom", "device-mismatch", "plain-python"],
)
def test_synchronous_failures_get_no_async_hint(exc: Exception) -> None:
    """A failure whose frame IS the culprit must not be labelled misdirection."""
    assert run_artifacts._async_cuda_fault_hint(exc) is None


# ---------------------------------------------------------------------------
# #2500: the per-call sink was attached to every strategy but fed only by the
# four whose image logging calls feed_report_case_recorder, so reconstruction
# runs (n2n) wrote no per_call_metrics.csv. The loop now feeds it, once per batch.
# ---------------------------------------------------------------------------


class _SelfFeedingStrategy(_PerBatchValueStrategy):
    """Feeds the sink from inside validation_step, as GAN/diffusion do."""

    def validation_step(self, input_batch, target_batch, batch_idx=0):
        out = super().validation_step(input_batch, target_batch, batch_idx)
        self._per_case_metric_sink.observe(case_id="own", metrics=out, step=7)
        return out


@pytest.mark.parametrize("strategy_cls", [_PerBatchValueStrategy, _SelfFeedingStrategy])
def test_every_strategy_records_one_per_call_row_per_batch(strategy_cls):
    from spectramr.infrastructure.reporting.cases.metric_sink import PerCallMetricSink

    batches = [
        {"input": torch.randn(2, 1, 8, 8), "target": torch.randn(2, 1, 8, 8)} for _ in range(3)
    ]
    pipeline, logging_cfg = _val_pipeline(batches)
    strategy = strategy_cls(logging_cfg)
    strategy._per_case_metric_sink = PerCallMetricSink(enabled=True)
    validation_run._run_validation(pipeline, strategy, iteration=7, epoch=0, logging_service=None)
    rows = strategy._per_case_metric_sink._rows
    assert len(rows) == 3
    assert {r["step"] for r in rows} == {7}
    if strategy_cls is _PerBatchValueStrategy:
        assert [r["batch_index"] for r in rows] == [0, 1, 2]
# validation.per_batch_rows -- one row per validation batch beside the CSV, and
# --validate-only. Both drive the real code so the knob and the flag are
# observed to fire, not read to exist.
# ---------------------------------------------------------------------------


def _val_pipeline_with_rows(batches, tmp_path):
    """The #1347 harness with ``per_batch_rows`` on and a training CSV to sit beside.

    ``_run_validation`` reads the knob off the STRATEGY's config, which in
    production is the same TrainingSettings the pipeline holds.
    """
    from types import SimpleNamespace

    from tests.utils.config_block_stub import block_stub

    pipeline, logging_cfg = _val_pipeline(batches)
    validation_cfg = block_stub(
        "validation",
        num_validation_batches=len(batches),
        num_samples=None,
        effective_val_batch_size=1,
        per_batch_rows=True,
    )
    pipeline.config = SimpleNamespace(
        validation=validation_cfg,
        logging=pipeline.config.logging,
        data=pipeline.config.data,
        model=pipeline.config.model,
        metrics=pipeline.config.metrics,
    )
    strategy = _PerBatchValueStrategy(logging_cfg)
    strategy.config = SimpleNamespace(logging=logging_cfg, validation=validation_cfg)
    return pipeline, strategy, tmp_path / "logs" / "training_metrics.csv"


def test_per_batch_rows_land_beside_the_validation_csv_with_their_identifiers(tmp_path):
    import csv

    batches = [
        {
            "input": torch.randn(1, 1, 8, 8),
            "target": torch.randn(1, 1, 8, 8),
            "subject_id": [f"subject_{i}"],
            "contrast": ["T1"],
            "slice_index": torch.tensor([i]),
        }
        for i in range(3)
    ]
    pipeline, strategy, csv_file = _val_pipeline_with_rows(batches, tmp_path)
    validation_run._run_validation(
        pipeline,
        strategy,
        iteration=2000,
        epoch=4,
        logging_service=None,
        csv_file=str(csv_file),
    )
    rows_path = validation_rows.validation_batches_csv_for(csv_file)
    assert rows_path.name == "validation_batches.csv"
    assert rows_path.parent == validation_rows.validation_csv_for(csv_file).parent
    with rows_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["subject_id"] for r in rows] == ["subject_0", "subject_1", "subject_2"]
    assert [r["slice_index"] for r in rows] == ["0", "1", "2"]
    assert [r["iteration"] for r in rows] == ["2000"] * 3
    assert [float(r["score"]) for r in rows] == [1.0, 1.0, 1.0]


def test_per_batch_rows_are_off_by_default_and_need_a_csv_to_sit_beside(tmp_path):
    batches = [{"input": torch.randn(1, 1, 8, 8), "target": torch.randn(1, 1, 8, 8)}]
    pipeline, logging_cfg = _val_pipeline(batches)
    csv_file = tmp_path / "logs" / "training_metrics.csv"
    validation_run._run_validation(
        pipeline,
        _PerBatchValueStrategy(logging_cfg),
        iteration=1,
        epoch=0,
        logging_service=None,
        csv_file=str(csv_file),
    )
    assert not validation_rows.validation_batches_csv_for(csv_file).exists()
    pipeline, strategy, _ = _val_pipeline_with_rows(batches, tmp_path)
    validation_run._run_validation(pipeline, strategy, iteration=1, epoch=0, logging_service=None)
    assert not (tmp_path / "logs" / "validation_batches.csv").exists()


def test_the_test_split_always_writes_per_slice_rows(tmp_path):
    batches = [{"input": torch.randn(1, 1, 8, 8), "target": torch.randn(1, 1, 8, 8)}]
    pipeline, logging_cfg = _val_pipeline(batches)
    pipeline.data_loaders["test"] = pipeline.data_loaders["val"]
    csv_file = tmp_path / "test" / "training_metrics.csv"
    validation_run._run_validation(
        pipeline,
        _PerBatchValueStrategy(logging_cfg),
        iteration=1,
        epoch=0,
        logging_service=None,
        csv_file=str(csv_file),
        split="test",
    )
    assert validation_rows.validation_batches_csv_for(csv_file).exists()


def test_validate_only_grades_resumed_weights_once_and_refuses_none(tmp_path):
    """The flag drives ``TrainingLoop.evaluate`` at the resumed step and writes
    beside the training CSV; without weights it raises rather than scoring the
    initialisation."""
    seen: dict = {}

    class _Loop:
        def evaluate(self, *, iteration, epoch, csv_file):
            seen.update(iteration=iteration, epoch=epoch, csv_file=csv_file)
            return {"val_nex_equivalent": 8.7}

    paths = {"csv_log_file": str(tmp_path / "logs" / "training_metrics.csv")}
    result = execute._validate_only_result(_Loop(), paths, 25000, "ckpt/epoch_50", None)
    assert seen == {"iteration": 25000, "epoch": 0, "csv_file": paths["csv_log_file"]}
    assert result["validate_only"] is True and result["iterations_completed"] == 0
    assert result["resumed_step"] == 25000
    assert result["best_metrics"] == {"val_nex_equivalent": 8.7}
    with pytest.raises(ValueError, match="--validate-only needs weights"):
        execute._validate_only_result(_Loop(), paths, 0, None, None)
    assert "validate_only" in train_mod.run_training_pipeline.__code__.co_varnames


def test_validate_only_grades_a_parameter_free_solver_without_weights(tmp_path):
    """Only a DECLARED parameter-free model is graded with no checkpoint; the
    default still refuses (planted: a network with no weights raises)."""

    class _Loop:
        def evaluate(self, *, iteration, epoch, csv_file):
            return {"val_sense_psnr": 31.0}

    result = execute._validate_only_result(_Loop(), {}, 0, None, None, parameter_free=True)
    assert result["success"] and result["parameter_free"] is True
    assert result["weights"] == "none: parameter-free model"
    with pytest.raises(ValueError, match="--validate-only needs weights"):
        execute._validate_only_result(_Loop(), {}, 0, None, None, parameter_free=False)
    assert "_parameter_free" in resume.resume_run.__code__.co_varnames


def test_per_batch_rows_score_a_volume_batch_slice_by_slice(tmp_path):
    """A whole-volume validation loader (m4raw) gives one row per SLICE, with the
    depth index as ``slice_index``, not one row per volume."""
    import csv

    batches = [
        {
            "input": torch.randn(1, 1, 8, 8, 3),
            "target": torch.randn(1, 1, 8, 8, 3),
            "subject_id": ["subject_0"],
            "contrast": ["T2"],
        }
    ]
    pipeline, strategy, csv_file = _val_pipeline_with_rows(batches, tmp_path)
    validation_run._run_validation(
        pipeline, strategy, iteration=10, epoch=1, logging_service=None, csv_file=str(csv_file)
    )
    with validation_rows.validation_batches_csv_for(csv_file).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [r["slice_index"] for r in rows] == ["0", "1", "2"]
    assert [r["subject_id"] for r in rows] == ["subject_0"] * 3
    assert [r["n_samples"] for r in rows] == ["1"] * 3



# ---------------------------------------------------------------------------
# A run's success is earned, and a failed run overwrites the last summary
# (#181, #182). These drive the real `run_training_pipeline` with the loop
# stubbed, so the observed write is the production call site, not a helper.
# ---------------------------------------------------------------------------


class TestRunSummaryRecordsFailure:
    def _run(self, monkeypatch, tmp_path, loop):
        cfg = TrainingSettings.settings_from_dict(_config_dict(tmp_path))
        monkeypatch.setattr(finalise, "maybe_run_reporting", lambda *a, **k: None)
        monkeypatch.setattr(training_loop_mod, "_execute_training_loop", loop)
        result = train_mod.run_training_pipeline(cfg, env=_env(cfg), device="cpu")
        return result, json.loads((tmp_path / "run_summary.json").read_text())

    @staticmethod
    def _raise(exc):
        def _loop(*a, **k):
            raise exc

        return _loop

    def test_a_crash_overwrites_a_stale_success_summary(self, monkeypatch, tmp_path):
        """The #182 shape: an OOM re-run left the previous run's success: true."""
        (tmp_path / "run_summary.json").write_text(
            json.dumps({"success": True, "run_id": "previous-run"})
        )
        result, summary = self._run(
            monkeypatch, tmp_path, self._raise(MemoryError("CUDA out of memory"))
        )
        assert result["success"] is False
        assert summary["success"] is False
        assert summary["error_type"] == "MemoryError"
        assert "CUDA out of memory" in summary["error"]
        assert summary["run_id"] != "previous-run"

    def test_validation_raising_fails_the_run_with_its_reason(self, monkeypatch, tmp_path):
        """What `_run_validation` raises when every batch failed, e.g. the
        #181(a) `Unknown dc_method 'adaptive'` now that diffusion re-raises it."""
        exc = RuntimeError("Validation produced zero successful batches: Unknown dc_method")
        result, summary = self._run(monkeypatch, tmp_path, self._raise(exc))
        assert result["success"] is False
        assert summary["success"] is False
        assert summary["error_type"] == "RuntimeError"
        assert "Unknown dc_method" in summary["error"]

    def test_nan_validation_fails_the_run(self, monkeypatch, tmp_path):
        """`_run_validation` raises when every metric is non-finite."""
        exc = RuntimeError("Validation produced 4 successful batch(es) but EVERY metric is NaN")
        result, summary = self._run(monkeypatch, tmp_path, self._raise(exc))
        assert result["success"] is False
        assert summary["success"] is False
        assert "EVERY metric is NaN" in summary["error"]

    def test_the_loop_verdict_reaches_the_summary(self, monkeypatch, tmp_path):
        """Zero validation numbers: the loop returns the verdict, the summary
        records it with the counts that justify it."""
        verdict = {
            "success": False,
            "error": "Validation ran 2 time(s) and produced no finite metric",
            "validation_events": 2,
            "validation_events_with_finite_metric": 0,
        }
        result, summary = self._run(monkeypatch, tmp_path, lambda *a, **k: dict(verdict))
        assert result["success"] is False
        assert summary["success"] is False
        assert "no finite metric" in summary["error"]
        assert summary["validation_events"] == 2
        assert summary["validation_events_with_finite_metric"] == 0

    def test_an_absent_success_flag_is_not_recorded_as_success(self, monkeypatch, tmp_path):
        _, summary = self._run(monkeypatch, tmp_path, lambda *a, **k: {"iterations_completed": 1})
        assert summary["success"] is None

    def test_a_build_failure_overwrites_a_stale_success_summary(self, monkeypatch, tmp_path):
        class _Boom:
            def __init__(self, *a, **k):
                pass

            def build_environment(self, **_kwargs):
                raise RuntimeError("generator construction failed")

        (tmp_path / "run_summary.json").write_text(json.dumps({"success": True}))
        cfg = TrainingSettings.settings_from_dict(_config_dict(tmp_path))
        monkeypatch.setattr(environment, "TrainingEnvironmentDirector", _Boom)
        result = train_mod.run_training_pipeline(cfg, device="cpu")
        summary = json.loads((tmp_path / "run_summary.json").read_text())
        assert result["success"] is False
        assert summary["success"] is False
        assert "generator construction failed" in summary["error"]

    def test_only_rank_zero_writes_the_failure_summary(self, monkeypatch, tmp_path):
        monkeypatch.setattr(environment, "is_rank_zero", lambda _cfg: False)
        cfg = TrainingSettings.settings_from_dict(_config_dict(tmp_path))
        monkeypatch.setattr(
            training_loop_mod, "_execute_training_loop", self._raise(RuntimeError("x"))
        )
        result = train_mod.run_training_pipeline(cfg, env=_env(cfg), device="cpu")
        assert result["success"] is False
        assert not (tmp_path / "run_summary.json").exists()


class TestValidateOnlyEarnsItsSuccess:
    @staticmethod
    def _result(metrics):
        loop = SimpleNamespace(evaluate=lambda **k: metrics)
        return execute._validate_only_result(loop, {}, 0, "ckpt.pt", None)

    def test_a_finite_metric_passes(self):
        assert self._result({"val_psnr": 30.0})["success"] is True

    @pytest.mark.parametrize("metrics", [{}, {"val_psnr": float("nan")}, {"validation_error": 1.0}])
    def test_measuring_nothing_fails(self, metrics):
        result = self._result(metrics)
        assert result["success"] is False
        assert "no finite metric" in result["error"]


def test_validation_batches_are_moved_without_blocking_the_host() -> None:
    """Planted: a ``.to(device)`` on the validation batch bypasses the feed, the one mover."""
    from tests.fixtures.pipeline_source import training_source

    source = training_source()
    assert "val_batch.to(" not in source
    assert "_val_feed = open_feed(" in source


def test_declared_validate_only_grades_instead_of_training(monkeypatch, tmp_path):
    """``training.validate_only: true`` routes the pipeline to the one-pass grade
    without the CLI flag, never reaches the training loop, and stamps provenance.
    Without ``model.checkpoint_path`` the grade refuses (it would score the init)."""
    cfg_dict = _config_dict(tmp_path)
    cfg_dict["training"]["validate_only"] = True
    cfg = TrainingSettings.settings_from_dict(cfg_dict)
    seen: dict = {}

    def _no_training(*a, **k):
        raise AssertionError("a validate_only arm must not enter the training loop")

    real = execute._validate_only_result

    def _spy(loop, paths, start, weights, logging_service, **kw):
        seen["weights"] = weights
        return real(loop, paths, start, weights, logging_service, **kw)

    def _record(config, result, **kw):
        seen["provenance"] = kw.get("provenance")
        return result

    monkeypatch.setattr(training_loop_mod, "_execute_training_loop", _no_training)
    monkeypatch.setattr(execute, "_validate_only_result", _spy)
    monkeypatch.setattr(finalise, "_record_failed_run", _record)
    result = train_mod.run_training_pipeline(cfg, env=_env(cfg), device="cpu")
    assert seen["weights"] is None
    assert result["success"] is False and "--validate-only needs weights" in result["error"]
    assert seen["provenance"]["validate_only"] == {
        "applied": True,
        "declared": "training.validate_only",
    }


def test_validation_flatten_takes_every_volume_side_field_with_the_input():
    from types import SimpleNamespace

    from spectramr.data.batch_types import TrainingBatch
    from spectramr.pipelines.training.validation.staging import _flatten_validation_fields

    from spectramr.config.schemas.model import ModelConfigSchema

    config = SimpleNamespace(model=ModelConfigSchema(spatial_dims=2))
    batch = TrainingBatch(
        input=torch.rand(2, 1, 4, 4, 3),
        target=torch.rand(2, 1, 4, 4, 3),
        mask=torch.ones(2, 1, 4, 4, 3),
    )
    _flatten_validation_fields(batch, config, None)
    assert batch.input.shape == (6, 1, 4, 4)
    assert batch.target.shape == (6, 1, 4, 4)
    assert batch.mask.shape == (6, 1, 4, 4)

    marker_batch = {
        "input": torch.rand(2, 1, 4, 4, 3),
        "target": torch.rand(2, 1, 4, 4, 3),
        "marker": torch.rand(2, 1, 4, 4, 3),
    }
    _flatten_validation_fields(marker_batch, config, None)
    assert marker_batch["marker"].shape == marker_batch["input"].shape == (6, 1, 4, 4)


@pytest.mark.parametrize("spatial_dims", [2, 3])
@pytest.mark.parametrize("key", ["contrast_id", "contrast_idx"])
def test_validation_flatten_gives_each_slice_its_volumes_contrast(key, spatial_dims, monkeypatch):
    """PLANTED: ids left per volume meet per-slice rows, and the reconstruction step refuses them."""
    from types import SimpleNamespace

    from spectramr.data.batch_types import TrainingBatch
    from spectramr.infrastructure.training.strategies.reconstruction import _batch_contrast_id
    from spectramr.pipelines.training.validation.staging import _flatten_validation_fields

    staging = "spectramr.pipelines.training.validation.staging"
    monkeypatch.setattr(f"{staging}._validation_spatial_dims", lambda config: spatial_dims)
    config = SimpleNamespace()
    volume = torch.rand(2, 1, 4, 4, 3)
    ids = torch.tensor([0, 2])
    loaded = {key: ids, "other": torch.tensor([5, 6])}
    batch = TrainingBatch(input=volume, target=volume, metadata=loaded)
    dict_batch = {"input": volume, "target": volume, **loaded}
    expected = [0, 0, 0, 2, 2, 2] if spatial_dims == 2 else [0, 2]
    for b in (batch, dict_batch):
        _flatten_validation_fields(b, config, None)
        rows = b.input if b is batch else b["input"]
        contrast, other = _batch_contrast_id(b, rows), b.get("other")
        assert contrast is not None and contrast.tolist() == expected
        assert other is not None and other.tolist() == [5, 6]
    assert loaded[key] is ids  # the validation twin still holds the batch as loaded


def test_validation_side_field_is_padded_like_the_input_and_foreign_volumes_are_left():
    from types import SimpleNamespace

    from spectramr.data.batch_types import TrainingBatch
    from spectramr.pipelines.training.validation.staging import _flatten_validation_fields

    from spectramr.config.schemas.model import ModelConfigSchema

    config = SimpleNamespace(
        model=ModelConfigSchema(spatial_dims=2),
        data=SimpleNamespace(sampling=SimpleNamespace(patch_size=[256, 256, 1])),
    )
    batch = TrainingBatch(
        input=torch.rand(2, 1, 200, 200, 3),
        target=torch.rand(2, 1, 200, 200, 3),
        mask=torch.ones(2, 1, 200, 200, 3),
    )
    _flatten_validation_fields(batch, config, None)
    assert batch.input.shape == (6, 1, 256, 256)
    assert batch.mask.shape == batch.input.shape

    dict_batch = {
        "input": torch.rand(2, 1, 200, 200, 3),
        "target": torch.rand(2, 1, 200, 200, 3),
        "marker": torch.rand(2, 1, 200, 200, 3),
        "other_volume": torch.rand(2, 1, 100, 100, 3),
    }
    _flatten_validation_fields(dict_batch, config, None)
    assert dict_batch["marker"].shape == (6, 1, 256, 256)
    assert dict_batch["other_volume"].shape == (2, 1, 100, 100, 3)


def test_preprocess_validation_tensor_follows_registry_rank_over_yaml_default(monkeypatch):
    """A 3-D-native registered model keeps depth even when YAML omits spatial_dims."""
    from spectramr.config.schemas.model import ModelConfigSchema
    from spectramr.models.capabilities import ModelCapabilities
    from spectramr.models.registry import MODEL_REGISTRY

    caps = ModelCapabilities(spatial_dims=(3,))
    monkeypatch.setitem(MODEL_REGISTRY, "_test_vol3d", {"class": None, "mode": "x", "capabilities": caps})
    cfg = SimpleNamespace(
        model=ModelConfigSchema(model_type="_test_vol3d"),
        data=SimpleNamespace(sampling=SimpleNamespace(patch_size=[32, 32, 3])),
    )
    t = torch.randn(1, 1, 32, 32, 3)
    assert staging._preprocess_validation_tensor(t, cfg).shape == (1, 1, 32, 32, 3)


# ---------------------------------------------------------------------------
# Stage A residual calibration: the production pipeline swaps the split and writes the artifact
# ---------------------------------------------------------------------------


def test_a_calibration_pass_swaps_the_split_and_writes_the_artifact(monkeypatch, tmp_path):
    """Invariant 16: run_training_pipeline (stubbed env and loop) fires both calibration hooks.

    The swap is observed on the config the loop validates with, and the finish on the artifact
    the strategy's ``finish_residual_calibration`` writes and the result names.
    """
    import spectramr.infrastructure.builders.directors.test_split as test_split
    from spectramr.config.schemas.validation import (
        ValidationConfigSchema,
        ValidationSamplingConfigSchema,
    )
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    cfg = TrainingSettings.settings_from_dict(_config_dict(tmp_path))
    source = cfg.data.source.model_copy(
        update={
            "index_path": "train.json",
            "validation_index_path": "val.json",
            "calibration_index_path": "cal.json",
        }
    )
    pairing = cfg.data.pairing.model_copy(update={"contrasts": ["T1", "T2"]})
    sampling = ValidationSamplingConfigSchema(residual={"calibrate": True})
    cfg = cfg.model_copy(
        update={
            "data": cfg.data.model_copy(update={"source": source, "pairing": pairing}),
            "validation": ValidationConfigSchema(sampling=sampling),
        }
    )
    # The manifests are not on disk; report the calibration split as verified disjoint.
    monkeypatch.setattr(test_split, "assert_calibration_split_verified", lambda s: None)
    validated_on = []

    def _validate(loop, *a, **k):
        validated_on.append(loop.config.data.source.validation_index_path)
        return {"success": True, "validate_only": True}

    monkeypatch.setattr(execute, "_validate_only_result", _validate)
    artifact = tmp_path / "best.pt.residual_calibration.json"

    def _finish(self):
        artifact.write_text("{}")
        return str(artifact)

    monkeypatch.setattr(
        ReconstructionTrainingStrategy, "finish_residual_calibration", _finish, raising=False
    )
    result = train_mod.run_training_pipeline(cfg, env=_env(cfg), device="cpu", validate_only=True)
    assert validated_on == ["cal.json"]
    assert result["residual_calibration"] == str(artifact) and artifact.is_file()


# ---------------------------------------------------------------------------
# Held-out SEVERITY pass at the validation seam (held_out_pass.HeldOutPass)
# ---------------------------------------------------------------------------


def _held_out_strategy(logging_cfg, grid, *, mode="draw"):
    """A real strategy subclass whose step draws from the global RNG; a level scales the draw."""
    import contextlib

    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    class _Stub(BaseTrainingStrategy):
        validation_metrics_computer = None

        def __init__(self) -> None:
            gates = SimpleNamespace(
                held_out_severity_eval=grid is not None,
                held_out_severity_grid=grid,
                held_out_accelerations=None,
                held_out_severity_axes=None,
            )
            self.config = SimpleNamespace(
                logging=logging_cfg,
                validation=SimpleNamespace(gates=gates),
                model=SimpleNamespace(model_kwargs={}),
            )
            self.scale = 1.0
            self.entered: list[float] = []

        @contextlib.contextmanager
        def held_out_level(self, kind, level):
            self.entered.append(level)
            self.scale = level
            try:
                yield
            finally:
                self.scale = 1.0

        def _unpack_batch(self, batch):
            return batch.input, batch.target

        def reset_validation_metrics(self) -> None:
            pass

        def finalize_validation(self) -> dict:
            return {}

        def validation_step(self, input_batch, target_batch, batch_idx=0):
            # Deterministic modes: the threaded rank harness shares one global RNG.
            if mode == "inert":
                return {"val_draw": float(batch_idx + 1)}
            if mode == "zero_first":
                return {"val_draw": 0.0 if batch_idx == 0 else float(batch_idx) * self.scale}
            if mode == "nan":
                return {"val_draw": float("nan"), "val_ood_accelerations": 0.0}
            return {"val_draw": float(torch.randn(()) * self.scale)}

    return _Stub()


def _validate_held_out(grid, *, split="val", mode="draw"):
    batches = _three_batches()
    pipeline, logging_cfg = _val_pipeline(batches)
    pipeline.data_loaders = {split: batches}
    strategy = _held_out_strategy(logging_cfg, grid, mode=mode)
    metrics = validation_run._run_validation(
        pipeline, strategy, iteration=1, epoch=0, logging_service=None, split=split
    )
    return metrics, strategy


def test_the_validation_seam_runs_each_declared_level_paired_with_the_batch():
    metrics, strategy = _validate_held_out([2.0, 3.0])
    assert strategy.entered == [2.0, 3.0] * 3  # every level on every batch
    assert metrics["val_heldout_severities"] == 2.0
    # Paired draws: each held-out score is s x the in-distribution score of its batch.
    assert metrics["val_draw_heldout_x2"] == pytest.approx(2.0 * metrics["val_draw"], rel=1e-6)
    assert metrics["val_draw_heldout_x3"] == pytest.approx(3.0 * metrics["val_draw"], rel=1e-6)


def test_the_test_split_is_scored_in_distribution_only():
    metrics, strategy = _validate_held_out([2.0], split="test")
    assert strategy.entered == []
    assert not any("heldout" in k for k in metrics)


def test_an_undeclared_grid_leaves_rng_and_metrics_as_they_were():
    def _run(make_strategy):
        torch.manual_seed(5)
        pipeline, logging_cfg = _val_pipeline(_three_batches())
        metrics = validation_run._run_validation(
            pipeline, make_strategy(logging_cfg), iteration=1, epoch=0, logging_service=None
        )
        return metrics, torch.get_rng_state()

    held, held_rng = _run(lambda cfg: _held_out_strategy(cfg, None))
    plain, plain_rng = _run(_PerBatchDrawStrategy)
    assert torch.equal(held_rng, plain_rng)
    assert held == plain and "val_heldout_severities" not in held


def test_declaring_a_grid_changes_neither_the_id_metrics_nor_the_training_rng():
    def _run(grid):
        torch.manual_seed(5)
        pipeline, logging_cfg = _val_pipeline(_three_batches())
        metrics = validation_run._run_validation(
            pipeline, _held_out_strategy(logging_cfg, grid), iteration=1, epoch=0,
            logging_service=None,
        )
        return metrics, torch.get_rng_state()

    plain, plain_rng = _run(None)
    graded, graded_rng = _run([2.0, 3.0])
    assert graded["val_draw"] == plain["val_draw"]
    assert torch.equal(graded_rng, plain_rng)


def test_an_all_nan_pass_still_fails_beside_count_keys():
    """#181: a count key (val_ood_accelerations, val_heldout_severities) is not a finite metric."""
    with pytest.raises(RuntimeError, match="EVERY metric is non-finite"):
        _validate_held_out(None, mode="nan")


def _twin_seam_strategy(logging_cfg, levels):
    """A strategy whose step scores the input and target it is handed; a fake twin adds the level."""
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    class _Twin:
        def __init__(self) -> None:
            self.calls: list[float] = []

        def corrupt(self, raw_input, level, *, batch_idx):
            self.calls.append(level)
            return raw_input + level

    class _Stub(BaseTrainingStrategy):
        validation_metrics_computer = None

        def __init__(self) -> None:
            gates = SimpleNamespace(
                held_out_severity_eval=True,
                held_out_severity_grid=None,
                held_out_accelerations=None,
                held_out_severity_axes=None,
                held_out_twin=SimpleNamespace(levels=list(levels)),
            )
            self.config = SimpleNamespace(
                logging=logging_cfg,
                validation=SimpleNamespace(gates=gates),
                model=SimpleNamespace(model_kwargs={}),
            )
            self.validation_twin = _Twin()

        def reset_validation_metrics(self) -> None:
            pass

        def finalize_validation(self) -> dict:
            return {}

        def validation_step(self, input_batch, target_batch, batch_idx=0):
            return {
                "val_in": float(input_batch.mean()),
                "val_tgt": float(target_batch.mean()),
                "val_draw": float(torch.randn(())),
            }

    return _Stub()


def _validate_twin(levels, *, split="val"):
    batches = _three_batches()
    pipeline, logging_cfg = _val_pipeline(batches)
    pipeline.data_loaders = {split: batches}
    strategy = _twin_seam_strategy(logging_cfg, levels)
    metrics = validation_run._run_validation(
        pipeline, strategy, iteration=1, epoch=0, logging_service=None, split=split
    )
    return metrics, strategy


def test_the_seam_substitutes_only_the_loaded_input_at_each_twin_level():
    metrics, strategy = _validate_twin([1.0, 2.0])
    assert strategy.validation_twin.calls == [1.0, 2.0] * 3
    assert metrics["val_valtwin_levels"] == 2.0
    assert metrics["val_in_valtwin_x1"] == pytest.approx(metrics["val_in"] + 1.0, rel=1e-5)
    assert metrics["val_in_valtwin_x2"] == pytest.approx(metrics["val_in"] + 2.0, rel=1e-5)
    assert metrics["val_tgt_valtwin_x2"] == pytest.approx(metrics["val_tgt"], rel=1e-6)
    # Paired: each level replays the in-distribution draw of its batch.
    assert metrics["val_draw_valtwin_x2"] == pytest.approx(metrics["val_draw"], rel=1e-6)


def test_the_test_split_never_runs_the_validation_twin():
    metrics, strategy = _validate_twin([1.0], split="test")
    assert strategy.validation_twin.calls == []
    assert not any("valtwin" in k for k in metrics)


def _twin_config(pipeline_cfg, levels=(1.0, 1.25)):
    """A config carrying a real validation twin, on the seam harness's data stub."""
    from spectramr.config.schemas.held_out import HeldOutTwinConfigSchema
    from spectramr.config.schemas.physics import DigitalTwinConfig

    twin = DigitalTwinConfig(enabled=True, marker_type="none", enable_motion=True)
    gates = SimpleNamespace(
        held_out_severity_eval=True,
        held_out_severity_grid=None,
        held_out_accelerations=None,
        held_out_severity_axes=None,
        held_out_twin=HeldOutTwinConfigSchema(levels=list(levels), twin=twin),
    )
    data = SimpleNamespace(
        acquisition=SimpleNamespace(phase_encode_axis=None), sampling=pipeline_cfg.data.sampling
    )
    return SimpleNamespace(
        logging=pipeline_cfg.logging,
        validation=SimpleNamespace(gates=gates),
        model=SimpleNamespace(model_kwargs={}, input_type="image"),
        physics=SimpleNamespace(field_strength=3.0),
        data=data,
        metrics=pipeline_cfg.metrics,
    )


def test_a_complex_validation_input_is_served_end_to_end():
    """Peek, adapter and seam on a complex batch: the twin reads it before the interleave."""
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    torch.manual_seed(0)
    batches = [
        {
            "input": torch.randn(2, 1, 8, 8, dtype=torch.complex64),
            "target": torch.rand(2, 2, 8, 8),
        }
        for _ in range(2)
    ]
    pipeline, _logging_cfg = _val_pipeline(batches)
    pipeline.data_loaders = {"val": batches}
    config = _twin_config(pipeline.config)

    class _Scores(BaseTrainingStrategy):
        validation_metrics_computer = None

        def __init__(self) -> None:
            self.config = config

        def reset_validation_metrics(self) -> None:
            pass

        def finalize_validation(self) -> dict:
            return {}

        def validation_step(self, input_batch, target_batch, batch_idx=0):
            # The model sees the interleaved (B, 2C, H, W) real tensor, ID and twin alike.
            assert not torch.is_complex(input_batch) and input_batch.shape[1] == 2
            return {"val_err": float((input_batch - target_batch).abs().mean())}

    strategy = _Scores()
    twin.peek_validation_twin(pipeline, strategy, config)
    assert strategy.validation_twin.layout == "complex"
    metrics = validation_run._run_validation(
        pipeline, strategy, iteration=1, epoch=0, logging_service=None
    )
    assert metrics["val_valtwin_levels"] == 2.0
    assert {"val_err_valtwin_x1", "val_err_valtwin_x1.25"} <= set(metrics)
    assert metrics["val_err_valtwin_x1"] != metrics["val_err"]


def _peek_on(batches):
    pipeline, _logging_cfg = _val_pipeline([{"input": torch.zeros(1, 1, 8, 8)}])
    pipeline.data_loaders = {"val": batches}
    strategy = SimpleNamespace()
    twin.peek_validation_twin(pipeline, strategy, _twin_config(pipeline.config))
    return strategy


def test_the_startup_peek_refuses_an_ambiguous_input_and_restores_every_rng():
    import random

    import numpy as np

    from spectramr.domain.exceptions import ConfigurationError

    class _DrawingLoader:
        """Draws from all three global streams when iterated, as a shuffling sampler would."""

        def __iter__(self):
            torch.rand(1), np.random.rand(), random.random()
            # Real input with two channels: magnitudes or interleaved real/imag.
            yield {"input": torch.rand(2, 2, 8, 8), "target": torch.rand(2, 2, 8, 8)}

    batches = _DrawingLoader()
    torch.manual_seed(9)
    np.random.seed(9)
    random.seed(9)
    before = (torch.get_rng_state(), np.random.get_state()[1].copy(), random.getstate())
    with pytest.raises(ConfigurationError, match="real/imaginary interleaved"):
        _peek_on(batches)
    assert torch.equal(torch.get_rng_state(), before[0])
    assert (np.random.get_state()[1] == before[1]).all() and random.getstate() == before[2]


def test_the_startup_peek_runs_the_twin_once_at_the_highest_level(monkeypatch):
    from spectramr.infrastructure.training.held_out_twin import ValidationTwinAdapter

    seen: list = []
    real = ValidationTwinAdapter.corrupt
    monkeypatch.setattr(
        ValidationTwinAdapter,
        "corrupt",
        lambda self, x, level, *, batch_idx: seen.append(level) or real(
            self, x, level, batch_idx=batch_idx
        ),
    )
    _peek_on([{"input": torch.rand(1, 1, 8, 8), "target": torch.rand(1, 1, 8, 8)}])
    assert seen == [1.25]


def test_the_peek_decides_on_every_rank_when_one_shard_is_empty(monkeypatch):
    from spectramr.domain.exceptions import ConfigurationError

    full = [{"input": torch.rand(1, 1, 8, 8), "target": torch.rand(1, 1, 8, 8)}]
    _, errors = _run_ranks(monkeypatch, _peek_on, [(full,), ([],)])
    assert all(isinstance(e, ConfigurationError) for e in errors), errors
    assert all("rank 1" in str(e) and "shard is empty" in str(e) for e in errors)


def test_ranks_that_load_different_layouts_are_refused_together(monkeypatch):
    from spectramr.domain.exceptions import ConfigurationError

    real = [{"input": torch.rand(1, 1, 8, 8), "target": torch.rand(1, 1, 8, 8)}]
    cplx = [{"input": torch.randn(1, 1, 8, 8, dtype=torch.complex64), "target": torch.rand(1, 2, 8, 8)}]
    _, errors = _run_ranks(monkeypatch, _peek_on, [(real,), (cplx,)])
    assert all(isinstance(e, ConfigurationError) and "different input layouts" in str(e) for e in errors)


def test_the_training_pipeline_fires_the_peek_before_stamping_the_plan(monkeypatch, tmp_path):
    cfg = TrainingSettings.settings_from_dict(_config_dict(tmp_path))
    env = _env(cfg)
    order: list = []
    monkeypatch.setattr(
        strategy_phase, "peek_validation_twin", lambda p, s, c: order.append(("peek", p, c))
    )
    monkeypatch.setattr(
        strategy_phase, "held_out_eval_provenance", lambda c, s: order.append(("plan",)) or None
    )
    monkeypatch.setattr(
        training_loop_mod,
        "_execute_training_loop",
        lambda *a, **k: {"success": True, "iterations_completed": 0},
    )
    assert train_mod.run_training_pipeline(cfg, env=env, device="cpu")["success"] is True
    assert [entry[0] for entry in order] == ["peek", "plan"]
    assert order[0][1] is env and order[0][2] is cfg


class _PerBatchDrawStrategy(_PerBatchValueStrategy):
    """The same step as the held-out stub, on a strategy with no held-out operator."""

    def validation_step(self, input_batch, target_batch, batch_idx=0):
        return {"val_draw": float(torch.randn(()))}


def test_an_operator_inert_on_every_rank_fails_after_the_reduction(monkeypatch):
    from spectramr.infrastructure.training.held_out_pass import HeldOutIdentityError

    def _validate():
        return _validate_held_out([2.0], mode="inert")[0]

    _, errors = _run_ranks(monkeypatch, _validate, [(), ()])
    assert all(isinstance(e, HeldOutIdentityError) for e in errors), errors


def test_a_degenerate_first_batch_does_not_fail_any_rank(monkeypatch):
    def _validate():
        return _validate_held_out([2.0], mode="zero_first")[0]

    results, errors = _run_ranks(monkeypatch, _validate, [(), ()])
    assert errors == [None, None]
    assert results[0]["val_draw_heldout_x2"] == pytest.approx(2.0 * results[0]["val_draw"])


def test_held_out_keys_are_identical_on_every_rank(monkeypatch):
    """Both ranks run the same levels, so the union all-reduce sees one key set."""

    def _validate():
        return _validate_held_out([1.5, 2.0])[0]

    results, errors = _run_ranks(monkeypatch, _validate, [(), ()])
    assert errors == [None, None]
    assert set(results[0]) == set(results[1])
    assert {"val_draw_heldout_x1.5", "val_draw_heldout_x2"} <= set(results[0])


class TestHealthReportRunsOncePerRun:
    """The fail-fast gate, the bootstrap witnesses and the strict audit share one report."""

    @staticmethod
    def _count_health_runs(tmp_path, monkeypatch, extra_config=None) -> int:
        from spectramr.infrastructure.validation import config_health_checker as chc
        from spectramr.infrastructure.validation import strict_audit

        calls: list[int] = []
        real = chc.ConfigHealthChecker.run_all_checks

        def _counting(self, config):
            calls.append(1)
            return real(self, config)

        monkeypatch.setattr(chc.ConfigHealthChecker, "run_all_checks", _counting)
        # The strict verdict is not under test; let the run reach the container.
        monkeypatch.setattr(strict_audit, "audit_exit_code", lambda *a, **k: 0)
        monkeypatch.setattr(
            training_loop_mod,
            "_execute_training_loop",
            lambda *a, **k: {"success": True, "iterations_completed": 0},
        )
        cfg_dict = _config_dict(tmp_path)
        cfg_dict.update(extra_config or {})
        cfg = TrainingSettings.settings_from_dict(cfg_dict)
        result = train_mod.run_training_pipeline(cfg, env=_env(cfg), device="cpu")
        assert result["success"] is True
        return len(calls)

    def test_a_train_run_computes_the_health_report_once(self, tmp_path, monkeypatch):
        assert self._count_health_runs(tmp_path, monkeypatch) == 1

    def test_enforce_at_train_reuses_the_same_report(self, tmp_path, monkeypatch):
        extra = {"audit": {"enforce_at_train": True}}
        assert self._count_health_runs(tmp_path, monkeypatch, extra) == 1

    @staticmethod
    def _plant_a_warning(monkeypatch):
        from spectramr.infrastructure.validation import config_health_checker as chc

        planted = chc.HealthCheckReport(
            results=[
                chc.HealthCheckResult(
                    passed=False,
                    check_name="planted_shared_warning",
                    message="planted",
                    severity="warning",
                )
            ]
        )
        monkeypatch.setattr(chc.ConfigHealthChecker, "run_all_checks", lambda self, c: planted)
        monkeypatch.setattr(
            training_loop_mod,
            "_execute_training_loop",
            lambda *a, **k: {"success": True, "iterations_completed": 0},
        )

    def test_the_bootstrap_witness_republishes_the_shared_report(
        self, tmp_path, monkeypatch, caplog
    ):
        self._plant_a_warning(monkeypatch)
        cfg = TrainingSettings.settings_from_dict(_config_dict(tmp_path))
        with caplog.at_level("WARNING", logger="spectramr.bootstrap"):
            train_mod.run_training_pipeline(cfg, env=_env(cfg), device="cpu")
        assert "health:planted_shared_warning" in caplog.text

    def test_the_strict_audit_judges_the_shared_report(self, tmp_path, monkeypatch):
        self._plant_a_warning(monkeypatch)
        cfg_dict = _config_dict(tmp_path)
        cfg_dict["audit"] = {"enforce_at_train": True}
        cfg = TrainingSettings.settings_from_dict(cfg_dict)
        result = train_mod.run_training_pipeline(cfg, env=_env(cfg), device="cpu")
        assert result["success"] is False
        assert "health:planted_shared_warning" in result["error"]


@pytest.mark.parametrize("cap", [1, 2, 3, 10])
def test_validation_cap_covers_the_same_samples_at_every_world_size(cap) -> None:
    """PLANTED: a per-rank islice scored ``cap`` batches on EACH rank, so 2 ranks covered 2x the set."""
    from contextlib import ExitStack

    from torch.utils.data import DataLoader, TensorDataset

    from spectramr.data.builders.data_loader_builder import wrap_with_distributed_sampler
    from spectramr.pipelines.training.validation.setup import _cap_validation_loader

    base = DataLoader(TensorDataset(torch.arange(9)), batch_size=2)

    def covered(world: int) -> list[int]:
        seen: list[int] = []
        for rank in range(world):
            loader = base if world == 1 else wrap_with_distributed_sampler(
                base, shuffle=False, num_replicas=world, rank=rank, seed=0, evaluation=True
            )
            with ExitStack() as scope:
                seen += [int(v) for batch in _cap_validation_loader(loader, cap, scope) for v in batch[0]]
            uncapped = sum(len(batch[0]) for batch in loader)
            assert uncapped == len(loader.sampler)  # the cap is lifted after the pass
        return sorted(seen)

    assert covered(1) == list(range(min(9, 2 * cap)))
    assert covered(2) == covered(1)
    assert covered(3) == covered(1)


def test_the_not_applicable_count_survives_the_cross_rank_reduction(monkeypatch):
    """The counter rides ``val_accum`` like ``::pos_inf``, so a rank that never saw one still joins."""
    key = "val_reference_noise_corrected_mse"
    na_key = aggregation._not_applicable_key(key)
    per_rank = [
        ({key: 0.8, na_key: 3.0}, {key: 2.0}, {key: 2.0}, 5, None),
        ({key: 0.3}, {key: 1.0}, {key: 1.0}, 1, None),
    ]
    results, errors = _run_ranks(monkeypatch, collectives._all_reduce_val_metrics, per_rank)
    assert errors == [None, None]
    assert results[0] == results[1]
    accum, finite, seen, weight = results[0]
    assert accum[na_key] == 3.0
    assert aggregation._not_applicable_count(accum, key) == 3.0
    assert weight == 6
    assert finite[key] == 3.0
    assert seen[key] == 3.0


class _MonitorStrategy(_PerBatchValueStrategy):
    """Scores ``val_reference_noise_corrected_mse`` per batch from ``plan`` (a float or a marker)."""

    def __init__(self, logging_cfg, plan):
        super().__init__(logging_cfg)
        self.plan = list(plan)

    def validation_step(self, input_batch, target_batch, batch_idx=0):
        return {"val_reference_noise_corrected_mse": self.plan[batch_idx], "val_psnr": 30.0}


def _monitored_pass(plan):
    batches = [
        {"input": torch.randn(1, 1, 8, 8), "target": torch.randn(1, 1, 8, 8)} for _ in plan
    ]
    pipeline, logging_cfg = _val_pipeline(batches)
    pipeline.config.early_stopping = SimpleNamespace(enabled=True, metric="val_reference_noise_corrected_mse")
    return validation_run._run_validation(
        pipeline, _MonitorStrategy(logging_cfg, plan), iteration=1, epoch=0, logging_service=None
    )


def test_a_pass_with_declared_not_applicable_slices_is_selectable_through_the_loop():
    """The production wiring of the count: loop -> accumulate -> summarise -> stamped row."""
    from spectramr.core.metrics.outcome import NotApplicableReason, NotApplicableSample

    na = NotApplicableSample(NotApplicableReason.NO_ANATOMY_UNDER_COIL_MAPS)
    metrics = _monitored_pass([0.2, na, 0.4, na, 0.6])
    assert metrics["val_reference_noise_corrected_mse"] == pytest.approx(0.4)
    assert metrics["val_monitor_coverage"] == 1.0
    assert metrics["val_monitor_samples_not_applicable"] == 2.0
    assert metrics["val_monitor_samples_skipped"] == 0.0
    assert metrics["val_samples_skipped_max"] == 0.0


def test_a_real_nan_beside_declared_slices_is_still_unselectable_through_the_loop():
    import math

    from spectramr.core.metrics.outcome import NotApplicableSample

    metrics = _monitored_pass([0.2, NotApplicableSample("r"), float("nan"), 0.4])
    assert math.isnan(metrics["val_reference_noise_corrected_mse"])
    assert metrics["val_monitor_coverage"] == pytest.approx(2 / 3)
    assert metrics["val_monitor_samples_not_applicable"] == 1.0
    assert metrics["val_monitor_samples_skipped"] == 1.0


def test_a_pass_of_only_declared_slices_is_unselectable_through_the_loop(caplog):
    import logging
    import math

    from spectramr.core.metrics.outcome import NotApplicableSample

    with caplog.at_level(logging.WARNING):
        metrics = _monitored_pass([NotApplicableSample("r")] * 3)
    assert math.isnan(metrics["val_reference_noise_corrected_mse"])
    assert metrics["val_monitor_coverage"] == 0.0
    assert any("not applicable to any of the 3" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# training.test_pass_only: the held-out test pass without a validation pass
# ---------------------------------------------------------------------------


def _test_only_run(monkeypatch, tmp_path, *, metrics, test_only=True):
    """The production pipeline on a declared checkpoint; returns its result and what it scored."""
    from spectramr.infrastructure.builders.directors import test_split
    from spectramr.pipelines import test_pass

    cfg = TrainingSettings.settings_from_dict(_config_dict(tmp_path))
    assert cfg.training is not None
    # The pass itself is stubbed, so the arm only has to declare a set, not hold a manifest.
    monkeypatch.setattr(test_split, "declares_test_set", lambda _cfg: True)
    source = cfg.data.source.model_copy(update={"test_pass": "infer"})
    cfg = cfg.model_copy(
        update={
            "data": cfg.data.model_copy(update={"source": source}),
            "model": cfg.model.model_copy(update={"checkpoint_path": "ckpt.pt"}),
            "training": cfg.training.model_copy(update={"test_pass_only": test_only}),
        }
    )
    scored: list = []
    monkeypatch.setattr(
        training_loop_mod.TrainingLoop,
        "evaluate",
        lambda self, *, split="val", **k: scored.append(split) or {"val_psnr": 30.0},
    )
    monkeypatch.setattr(
        test_pass,
        "run_test_pass",
        lambda *a, **k: scored.append(("test", k["weights"])) or {"metrics": metrics},
    )
    result = train_mod.run_training_pipeline(cfg, env=_env(cfg), device="cpu", validate_only=True)
    return result, scored


def test_a_test_only_run_scores_the_test_set_and_nothing_else(monkeypatch, tmp_path):
    result, scored = _test_only_run(monkeypatch, tmp_path, metrics={"psnr": 31.0})
    assert scored == [("test", "ckpt.pt")]
    assert result["success"] is True and result["test_metrics"] == {"psnr": 31.0}


def test_without_the_key_validation_still_runs_first(monkeypatch, tmp_path):
    _result, scored = _test_only_run(
        monkeypatch, tmp_path, metrics={"psnr": 31.0}, test_only=False
    )
    assert scored == ["val", ("test", "ckpt.pt")]


def test_a_test_only_run_that_measured_nothing_fails(monkeypatch, tmp_path):
    result, _scored = _test_only_run(monkeypatch, tmp_path, metrics={"psnr": float("nan")})
    assert result["success"] is False and "no finite metric" in result["error"]


@pytest.mark.parametrize(
    ("validate_only", "sanity", "test_index", "calibrate", "match"),
    [
        (False, False, "t.json", False, "needs validate_only"),
        (True, True, "t.json", False, "sanity-check run skips"),
        (True, False, None, False, "declares no held-out test set"),
        (True, False, "t.json", True, "fitted on the validation pass"),
    ],
)
def test_test_pass_only_is_refused_where_it_would_score_nothing(
    validate_only, sanity, test_index, calibrate, match
):
    from spectramr.pipelines.training.post_run import refuse_test_pass_only

    cfg = SimpleNamespace(
        training=SimpleNamespace(test_pass_only=True),
        data=SimpleNamespace(source=SimpleNamespace(test_index_path=test_index)),
        validation=SimpleNamespace(
            sampling=SimpleNamespace(residual=SimpleNamespace(calibrate=calibrate))
        ),
    )
    with pytest.raises(ValueError, match=match):
        refuse_test_pass_only(cfg, validate_only=validate_only, is_sanity_check=sanity)


def test_a_skipped_validation_still_counts_for_the_strategy_cadence(monkeypatch):
    """Planted: uncounted, the every-Nth-validation hallucination test would move to the test set."""
    from spectramr.infrastructure.training.strategies.diffusion.strategy import (
        DiffusionTrainingStrategy,
    )
    from spectramr.pipelines.training import post_run

    strategy = object.__new__(DiffusionTrainingStrategy)
    strategy.__dict__["_validation_events"] = 0
    seen = []
    monkeypatch.setattr(
        post_run,
        "_run_held_out_test_pass",
        lambda *a, **k: seen.append(strategy._validation_events),
    )
    execute._run_test_only(None, None, strategy, None, {}, 7, "ckpt.pt")
    assert seen == [1]
    with pytest.raises(ValueError, match="needs weights"):
        execute._run_test_only(None, None, strategy, None, {}, 7, None)
