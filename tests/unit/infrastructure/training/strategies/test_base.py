"""BaseTrainingStrategy: the per-step metrics accessor must not sync (#707)."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from spectramr.config.schemas.data import DataProcessingConfigSchema  # noqa: E402
from spectramr.infrastructure.training.strategies.base import (  # noqa: E402
    BaseTrainingStrategy,
)
from tests.utils.corpus import tracked_yamls  # noqa: E402


def test_get_last_metrics_does_not_sync_the_gpu(no_gpu_sync):
    no_gpu_sync(BaseTrainingStrategy.get_last_metrics)


def test_get_last_metrics_on_a_strategy_that_published_nothing(empty_metrics_is_safe):
    empty_metrics_is_safe(BaseTrainingStrategy.get_last_metrics)


def _capture_snapshot_kwargs(monkeypatch, tmp_path, tensors, domains=(True, True), **call_kwargs):
    """Drive `BaseTrainingStrategy.save_debug_snapshot` under a trace; report the views it chose.

    ``domains`` is the config SSOT's (predictions, targets) k-space declaration; the
    targets half is what turns on the authoritative (veto-bypassing) key set.
    """
    from types import SimpleNamespace

    from spectramr.core import snapshot_trace as st
    from spectramr.infrastructure.training.utils import domain_inference as di

    monkeypatch.setattr(di, "needs_ifft_for_visualization", lambda _cfg: domains)
    strategy = BaseTrainingStrategy.__new__(BaseTrainingStrategy)
    strategy.env = SimpleNamespace(run_output_dir=str(tmp_path))
    strategy.config = SimpleNamespace(data=SimpleNamespace(processing=DataProcessingConfigSchema()))
    trace = st.SnapshotTrace(phase="train", step=0)
    with st.active(trace):
        BaseTrainingStrategy.save_debug_snapshot(strategy, tensors, **call_kwargs)
    (stage,) = trace.stages
    prefix = f"strategy/{stage.name}."
    return {
        "authoritative_kspace_keys": {k for k, v in stage.views.items() if v.authoritative},
        "in_kspace_keys": {k for k, v in stage.views.items() if v.kspace},
        "extra": {k[len(prefix) :]: v for k, v in trace.extra.items() if k.startswith(prefix)},
    }


def test_cold_diffusion_degraded_keys_bypass_the_spectrum_veto(monkeypatch, tmp_path):
    """The tensor the model is actually fed must render as an image, not speckle.

    `q_sample` is `x_0 * mask`, so `noisy_kspace` is k-space by the same config
    declaration that covers `input` and `target`. Left off the authoritative set
    it fell through to the spectrum veto — the one the 2026-06-27 audit records
    as false-negating on normalized multicoil M4Raw — and the accelerated,
    zero-filled input rendered as raw, off-centre k-space.
    """
    seen = _capture_snapshot_kwargs(
        monkeypatch,
        tmp_path,
        {
            "noisy_kspace": torch.zeros(1, 2, 4, 4),
            "noisy_images": torch.zeros(1, 2, 4, 4),
            "mask": torch.ones(1, 1, 4, 4),
        },
        tag="diffusion_step",
        in_kspace_keys={"noisy_kspace"},
    )
    assert "noisy_kspace" in seen["authoritative_kspace_keys"]
    # `mask` is a 0/1 sampling pattern, NOT k-space: marking it would IFFT the
    # very picture that shows which lines were kept.
    assert "mask" not in seen["authoritative_kspace_keys"]
    # `noisy_images` must NOT be here. This set bypasses the veto
    # unconditionally, and the name is bound to a LATENT in the
    # latent-diffusion branch (`q_sample(latent_z0, ...)`), so membership would
    # IFFT a latent with nothing left to catch it. No emitter writes the key
    # today — the diffusion capture names it `noisy_kspace` — which is what
    # kept the hazard invisible: only a synthetic tensor dict like this one
    # puts it in scope at all.
    assert "noisy_images" not in seen["authoritative_kspace_keys"]


def _model_output_snapshot(monkeypatch, tmp_path, domains, **call_kwargs):
    tensors = {name: torch.zeros(1, 2, 4, 4) for name in ("model_output", "target", "input")}
    return _capture_snapshot_kwargs(
        monkeypatch, tmp_path, tensors, domains=domains, tag="model_output", **call_kwargs
    )


def test_image_emitting_model_output_is_not_marked_kspace(monkeypatch, tmp_path):
    """An image network on a k-space loader (EI ``standard_unet``, SSDU
    ``unrolled_reconstruction``) must not have its output IFFT'd into a crosshair."""
    seen = _model_output_snapshot(monkeypatch, tmp_path, (False, True))
    assert "model_output" not in seen["authoritative_kspace_keys"]
    assert "model_output" not in seen["in_kspace_keys"]
    assert {"target", "input"} <= seen["authoritative_kspace_keys"]


def test_image_emitting_model_output_overrides_a_caller_kspace_claim(monkeypatch, tmp_path):
    seen = _model_output_snapshot(
        monkeypatch, tmp_path, (False, True), in_kspace_keys={"model_output"}
    )
    assert "model_output" not in seen["in_kspace_keys"]


def test_kspace_emitting_model_output_bypasses_the_spectrum_veto(monkeypatch, tmp_path):
    """A k-space network (CONEX / Rep-EI ``complex_unet``) still gets its output IFFT'd."""
    seen = _model_output_snapshot(monkeypatch, tmp_path, (True, True))
    assert "model_output" in seen["authoritative_kspace_keys"]
    assert "model_output" in seen["in_kspace_keys"]


def test_extra_context_reaches_the_snapshot_writer(monkeypatch, tmp_path):
    """`extra` is how a snapshot says what its tensors were derived from.

    The cold path stamps `degradation_source` here; without forwarding, reading
    the PNG would still require cross-referencing `resolved_config.json`.
    """
    seen = _capture_snapshot_kwargs(
        monkeypatch,
        tmp_path,
        {"noisy_kspace": torch.zeros(1, 2, 4, 4)},
        tag="diffusion_step",
        extra={"degradation_source": "input"},
    )
    assert seen["extra"] == {"degradation_source": "input"}


def _bare_strategy(tmp_path, **env_kwargs):
    """A `BaseTrainingStrategy` with only what the snapshot helpers read."""
    from types import SimpleNamespace

    strategy = BaseTrainingStrategy.__new__(BaseTrainingStrategy)
    strategy.env = SimpleNamespace(run_output_dir=str(tmp_path), **env_kwargs)
    strategy.config = SimpleNamespace(data=None)
    return strategy


class TestProvenanceIsBuiltOncePerStrategy:
    def test_the_dataset_walk_is_not_paid_per_step(self, monkeypatch, tmp_path) -> None:
        """Non-negotiable 9: snapshots fire inside the training step, and the
        walk touches the dataset wrapper chain and the whole module tree.
        Nothing it reads changes after the environment is built."""
        from spectramr.infrastructure.training import snapshot_provenance as sp

        calls = {"n": 0}

        def _counting(*_args, **_kwargs):
            calls["n"] += 1
            return {"source": "train", "declared": {}, "incomplete": []}

        monkeypatch.setattr(sp, "build_snapshot_provenance", _counting)
        strategy = _bare_strategy(tmp_path, data_loaders={}, generator=None)

        first = BaseTrainingStrategy._snapshot_provenance(strategy)
        for _ in range(5):
            BaseTrainingStrategy._snapshot_provenance(strategy)
        assert calls["n"] == 1
        assert first is BaseTrainingStrategy._snapshot_provenance(strategy)

    def test_a_failure_to_introspect_never_reaches_the_caller(self, monkeypatch, tmp_path) -> None:
        """A diagnostic must never be the reason a training run dies."""
        from spectramr.infrastructure.training import snapshot_provenance as sp

        def _boom(*_args, **_kwargs):
            raise RuntimeError("dataset exploded")

        monkeypatch.setattr(sp, "build_snapshot_provenance", _boom)
        strategy = _bare_strategy(tmp_path, data_loaders={}, generator=None)
        assert BaseTrainingStrategy._snapshot_provenance(strategy) is None

    def test_a_failed_build_is_cached_too(self, monkeypatch, tmp_path) -> None:
        """`None` must mean "built, and it failed" — not "not built yet".

        Under `getattr(..., None)` the two were indistinguishable, so a strategy
        whose introspection raises re-ran the entire dataset/model walk on EVERY
        subsequent snapshot: the exact per-step cost the cache exists to avoid
        (non-negotiable 9), paid hardest by the runs already in trouble.
        """
        from spectramr.infrastructure.training import snapshot_provenance as sp

        calls = {"n": 0}

        def _boom(*_args, **_kwargs):
            calls["n"] += 1
            raise RuntimeError("dataset exploded")

        monkeypatch.setattr(sp, "build_snapshot_provenance", _boom)
        strategy = _bare_strategy(tmp_path, data_loaders={}, generator=None)
        for _ in range(5):
            assert BaseTrainingStrategy._snapshot_provenance(strategy) is None
        assert calls["n"] == 1


class TestStrategyMaskGeneratorReachesTheSnapshot:
    """The strategy's ``KSpaceMaskGenerator`` resolves the mask family itself, so
    the production snapshot must carry its record, not only the builder."""

    def _write(self, tmp_path, *, pattern=None):
        from types import SimpleNamespace

        from spectramr.infrastructure.training.utils.kspace_masks import KSpaceMaskGenerator

        strategy = _bare_strategy(tmp_path, data_loaders={}, generator=None)
        strategy.config = SimpleNamespace(
            training=SimpleNamespace(output_dir=str(tmp_path)),
            logging=None,
            data=SimpleNamespace(processing=DataProcessingConfigSchema()),
        )
        strategy.mask_generator = KSpaceMaskGenerator(
            num_timesteps=8, default_pattern="variable_density", accelerator_kwargs={"seed": 5}
        )
        if pattern is not None:
            strategy._snapshot_mask_pattern = lambda: pattern
        # The session stamps exactly this record into every manifest's ``provenance``.
        return strategy._snapshot_provenance("train")["applied"]["mask_generator"]

    def test_the_written_snapshot_names_the_family_the_strategy_used(self, tmp_path) -> None:
        record = self._write(tmp_path)
        assert record["family"] == "variable_density"
        assert record["mask_seed"] == 5

    def test_a_per_call_pattern_replaces_the_generator_default(self, tmp_path) -> None:
        assert self._write(tmp_path, pattern="random")["family"] == "random_cartesian"


class TestProvenanceNamesTheSplitItCameFrom:
    """`source` exists so a val snapshot cannot claim the train augmentation
    chain — they are built by *different* `tio.Compose` objects. A single
    train-built record reused everywhere asserts exactly that falsehood."""

    def test_each_source_gets_its_own_record_and_its_own_loader(
        self, monkeypatch, tmp_path
    ) -> None:
        from types import SimpleNamespace

        from spectramr.infrastructure.training import snapshot_provenance as sp

        seen = []

        def _record(_config, *, dataset=None, model=None, source="train", **_):
            seen.append((source, dataset))
            return {"source": source}

        monkeypatch.setattr(sp, "build_snapshot_provenance", _record)
        loaders = {
            "train": SimpleNamespace(dataset="TRAIN_DS"),
            "val": SimpleNamespace(dataset="VAL_DS"),
        }
        strategy = _bare_strategy(tmp_path, data_loaders=loaders, generator=None)

        train = BaseTrainingStrategy._snapshot_provenance(strategy, "train")
        val = BaseTrainingStrategy._snapshot_provenance(strategy, "val")

        assert train == {"source": "train"}
        assert val == {"source": "val"}
        # The val record must be built from the VAL loader, or `source` is a
        # label on the train chain rather than a claim about the val one.
        assert seen == [("train", "TRAIN_DS"), ("val", "VAL_DS")]

        # Still cached per source — one walk each, not one per snapshot.
        BaseTrainingStrategy._snapshot_provenance(strategy, "train")
        BaseTrainingStrategy._snapshot_provenance(strategy, "val")
        assert len(seen) == 2

    def test_the_phase_declaration_nests_and_restores(self, tmp_path) -> None:
        strategy = _bare_strategy(tmp_path)
        assert strategy._snapshot_phase == "train"
        with BaseTrainingStrategy.snapshot_source(strategy, "val"):
            assert strategy._snapshot_phase == "val"
            with BaseTrainingStrategy.snapshot_source(strategy, "test"):
                assert strategy._snapshot_phase == "test"
            # Restores the PREVIOUS value, not the class default — resetting to
            # "train" here would relabel the rest of an outer val block.
            assert strategy._snapshot_phase == "val"
        assert strategy._snapshot_phase == "train"

    def test_the_phase_is_restored_even_when_the_block_raises(self, tmp_path) -> None:
        strategy = _bare_strategy(tmp_path)
        with (
            pytest.raises(RuntimeError),
            BaseTrainingStrategy.snapshot_source(strategy, "val"),
        ):
            raise RuntimeError("validation blew up")
        assert strategy._snapshot_phase == "train"

    def test_the_virtual_fiducial_val_path_declares_itself(self) -> None:
        """The one live emitter. `validation_step` calls `_compute_losses_impl`
        directly, and that impl emits `vf_twin` — so the declaration has to be
        at the call, not on the emitter."""
        import inspect

        from spectramr.infrastructure.training.strategies import (
            virtual_fiducial_strategy as vf,
        )

        src = inspect.getsource(vf.ConcreteVirtualFiducialStrategy._validation_step_body)
        assert 'self.snapshot_source("val")' in src
        assert "self._compute_losses_impl(" in src


class _SyncCountingTensor:
    """Counts ``.detach()``, the first hop of every device->host reduction."""

    def __init__(self, real) -> None:
        self._real = real
        self.syncs = 0

    def detach(self):
        self.syncs += 1
        return self._real

    def __getattr__(self, name: str):
        return getattr(self._real, name)


class TestDeclaredMetricKeys:
    """#1682 -- the producer-declared CSV column hook.

    Base must declare NOTHING. The hook exists so a strategy that renames
    between knob and metric can bridge that rename itself; a base that declared
    anything would promise columns for strategies that never stamp them, which
    is the always-empty-column direction the header builder already rejected.
    """

    def test_base_declares_nothing(self):
        from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

        assert BaseTrainingStrategy.declared_metric_keys(object()) == frozenset()

    def test_hook_returns_a_set_not_a_list(self):
        from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

        result = BaseTrainingStrategy.declared_metric_keys(object())
        assert isinstance(result, frozenset), (
            "the header builder does `expected_loss_keys.update(...)`; a str "
            "return would silently splat into single characters"
        )


# ---------------------------------------------------------------------------
# The declared-loss contract (#1918, #1919)
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[5]
_SENSE_BRIDGE_ARM = (
    _REPO_ROOT
    / "experiments"
    / "inprogress"
    / "kspace_filling"
    / "experiment_11_sense_bridge_critic.yaml"
)


def _strategy_for(arm_path):
    """A real strategy carrying a real config and a recording logging service."""
    from types import SimpleNamespace

    from spectramr.config.settings import TrainingSettings

    assert arm_path.exists(), f"missing experiment config: {arm_path}"
    strategy = BaseTrainingStrategy.__new__(BaseTrainingStrategy)
    strategy.config = TrainingSettings.from_yaml(str(arm_path))
    strategy.logged = []
    strategy.logging_service = SimpleNamespace(
        log_info=lambda m: strategy.logged.append(("INFO", m)),
        log_warning=lambda m: strategy.logged.append(("WARN", m)),
    )
    return strategy


@pytest.fixture
def sense_bridge_strategy():
    return _strategy_for(_SENSE_BRIDGE_ARM)


class TestDeclaredLossKeysAreDerived:
    """The set the strategy must guarantee comes from the weight SSOT, and the
    builder's own skip set decides what it is NOT responsible for."""

    def test_the_domain_lists_are_seen(self, sense_bridge_strategy) -> None:
        """The lists this replaced read `losses.reconstruction` only, so this
        arm — which declares its objective in `kspace_losses`/`image_losses` —
        produced an EMPTY set and guaranteed no CSV column at all. ``sobolev_kspace``
        is declared with ``enabled: false`` (loss v2), so no column is guaranteed for it."""
        keys = sense_bridge_strategy._declared_loss_keys
        assert {"complex_l1", "sense_adjoint_l1", "hfen"} <= keys
        assert "sobolev_kspace" not in keys

    def test_builder_owned_losses_are_not_this_strategys_job(self, sense_bridge_strategy) -> None:
        """Subtracting the builder skip set is what stops a per-step phantom
        warning: `pre_dc_kspace` is declared and active, but the builder owns
        it and it reaches the CSV under a renamed key."""
        from spectramr.infrastructure.training.builders.loss_builder import (
            STRATEGY_MANAGED_LOSSES,
        )
        from spectramr.models.losses.reporting import active_loss_names

        keys = sense_bridge_strategy._declared_loss_keys
        assert not (keys & STRATEGY_MANAGED_LOSSES)
        declared = active_loss_names(sense_bridge_strategy._weight_table)
        assert "pre_dc_kspace" in declared, "fixture drift: arm no longer declares it"
        assert "pre_dc_kspace" not in keys

    def test_the_sets_are_cached_not_rebuilt_per_step(self, sense_bridge_strategy) -> None:
        """Non-negotiable 9 — this is read on the per-step path."""
        first = sense_bridge_strategy._declared_loss_keys
        assert sense_bridge_strategy._declared_loss_keys is first
        gated = sense_bridge_strategy._warmup_gated_loss_keys
        assert sense_bridge_strategy._warmup_gated_loss_keys is gated

    def test_they_survive_a_subclass_that_skips_setup(self) -> None:
        """Lazy `getattr` caching, not attributes assigned in setup: ten
        subclasses override `_setup_strategy_specific_components` without
        calling `super()`, and a missing attribute here is an AttributeError
        on the first training step."""
        strategy = _strategy_for(_SENSE_BRIDGE_ARM)
        assert not hasattr(strategy, "_declared_loss_key_cache")
        assert strategy._declared_loss_keys  # must build on first touch


class TestZeroFillAndReporting:
    """Fill silently, warn only on an absence the warm-up gate cannot explain."""

    @staticmethod
    def _produced(strategy, *, drop=(), add=()):
        keys = (set(strategy._declared_loss_keys) - set(drop)) | set(add)
        return {k: torch.zeros(()) for k in keys} | {"g_total_loss": torch.zeros(())}

    def test_a_gated_loss_absent_during_warmup_is_filled_without_warning(
        self, sense_bridge_strategy
    ) -> None:
        """`adversarial` is declared active but its branch is skipped while the
        gate holds. Warning here would emit one line per step for the whole
        warm-up — 1000 per run, on 58 arms, every one of them false."""
        gated = sense_bridge_strategy._warmup_gated_loss_keys
        assert "adversarial" in gated, "fixture drift: adversarial is not gated"

        losses = self._produced(sense_bridge_strategy, drop=gated)
        filled = sense_bridge_strategy._ensure_declared_losses_present(losses, iteration=0)

        assert filled == gated
        assert all(k in losses for k in gated), "the CSV column must exist from step 0"
        assert not [m for lvl, m in sense_bridge_strategy.logged if lvl == "WARN"]

    def test_the_same_absence_after_warmup_is_reported(self, sense_bridge_strategy) -> None:
        """Past the gate there is no excuse left, so it becomes a real finding."""
        gated = sense_bridge_strategy._warmup_gated_loss_keys
        losses = self._produced(sense_bridge_strategy, drop=gated)
        warmup = sense_bridge_strategy._weight_table.warmup_iterations

        sense_bridge_strategy._ensure_declared_losses_present(losses, iteration=warmup)
        warnings_ = [m for lvl, m in sense_bridge_strategy.logged if lvl == "WARN"]
        assert len(warnings_) == 1
        assert "adversarial" in warnings_[0]

    def test_an_unexplained_drop_is_reported_once_not_per_step(self, sense_bridge_strategy) -> None:
        """Non-negotiable 9: the training loop runs this every step."""
        for step in range(5):
            losses = self._produced(sense_bridge_strategy, drop={"complex_l1"})
            sense_bridge_strategy._ensure_declared_losses_present(losses, iteration=step)
        warnings_ = [m for lvl, m in sense_bridge_strategy.logged if lvl == "WARN"]
        assert len(warnings_) == 1, f"one warning per step: {warnings_}"
        assert "complex_l1" in warnings_[0]

    def test_a_new_defect_is_reported_even_after_an_earlier_one(
        self, sense_bridge_strategy
    ) -> None:
        """Warn-once must key on the SET, or the second drop is swallowed."""
        for drop in ({"complex_l1"}, {"complex_l1", "hfen"}):
            losses = self._produced(sense_bridge_strategy, drop=drop)
            sense_bridge_strategy._ensure_declared_losses_present(losses, iteration=5000)
        warnings_ = [m for lvl, m in sense_bridge_strategy.logged if lvl == "WARN"]
        assert len(warnings_) == 2
        assert "hfen" in warnings_[1]

    def test_nothing_is_filled_when_every_declared_loss_arrived(
        self, sense_bridge_strategy
    ) -> None:
        losses = self._produced(sense_bridge_strategy)
        before = dict(losses)
        filled = sense_bridge_strategy._ensure_declared_losses_present(losses, iteration=0)
        assert filled == frozenset()
        assert losses.keys() == before.keys()
        assert not sense_bridge_strategy.logged

    def test_presence_is_tested_on_the_canonical_name(self, sense_bridge_strategy) -> None:
        """A computer may key a declared loss in another case. A raw-string compare
        fills a duplicate key and reports a phantom miss every step."""
        from spectramr.models.losses.weights import canonical_loss_name

        assert canonical_loss_name("l2") == "l2"
        strategy = sense_bridge_strategy
        strategy._declared_loss_key_cache = frozenset({"l2"})
        strategy._warmup_gated_loss_key_cache = frozenset()

        losses = {"L2": torch.zeros(())}
        filled = strategy._ensure_declared_losses_present(losses, iteration=0)
        assert filled == frozenset(), "the term was already present under `L2`"
        assert "l2" not in losses
        assert not strategy.logged

    def test_the_zero_matches_the_device_of_the_losses_it_joins(
        self, sense_bridge_strategy
    ) -> None:
        """A CPU scalar landing in a CUDA loss dict forces a transfer on the
        per-step logging path (non-negotiable 9).

        The anchor is on ``meta`` deliberately.  A cpu anchor cannot fail this
        assertion: the fill's own default IS cpu, so ``torch.as_tensor(0.0)``
        -- the defect -- and ``torch.zeros((), device=device)`` -- the fix --
        both land there and the test passes either way.  ``meta`` is a device
        the defect has no way to reach, which is what makes the check real.
        """
        strategy = sense_bridge_strategy
        strategy._declared_loss_key_cache = frozenset({"complex_l1"})
        strategy._warmup_gated_loss_key_cache = frozenset()

        anchor = torch.zeros((), device="meta")
        assert anchor.device != torch.zeros(()).device, (
            "meta must differ from the cpu default, or this test is vacuous"
        )
        losses = {"g_total_loss": anchor}
        strategy._ensure_declared_losses_present(losses, iteration=9999)
        assert losses["complex_l1"].device == anchor.device

    def test_an_arm_declaring_nothing_fills_nothing(self, sense_bridge_strategy) -> None:
        strategy = sense_bridge_strategy
        strategy._declared_loss_key_cache = frozenset()
        losses = {"g_total_loss": torch.zeros(())}
        assert strategy._ensure_declared_losses_present(losses, iteration=0) == frozenset()
        assert list(losses) == ["g_total_loss"]


# --- channel guard: who builds the model input (#2240) ----------------------


def _guarded_train_step(cls, *, strategy_class: str | None, in_channels: int = 2):
    """Drive ``train_step`` far enough to hit the channel guard, return its error."""
    import types

    import torch
    from torch import nn

    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    assert issubclass(cls, ReconstructionTrainingStrategy)
    st = object.__new__(cls)
    st.config = types.SimpleNamespace(
        model=types.SimpleNamespace(
            model_type="configurable_unet", in_channels=in_channels, out_channels=2
        ),
        training=types.SimpleNamespace(strategy_class=strategy_class),
    )
    st.adapter_chains = {}
    st.env = types.SimpleNamespace(
        discriminator=None, generator=nn.Conv2d(2, 2, 1), opt_g=None
    )
    st._prepare_model_input = lambda x: x
    st.device = torch.device("cpu")
    inp = torch.rand(1, 8, 8, 8)  # 4 coils real-stacked: 8 channels against in_channels=2
    tgt = torch.rand(1, 2, 8, 8)
    try:
        st.train_step((inp, tgt), epoch=0, input_batch=inp, target_batch=tgt, iteration=1)
    except ValueError as exc:
        return exc
    return None


def _is_domain_mismatch(exc: BaseException | None) -> bool:
    return isinstance(exc, ValueError) and "DomainMismatch" in str(exc)


def test_channel_guard_raises_for_a_strategy_that_passes_the_batch_through():
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    assert _is_domain_mismatch(
        _guarded_train_step(ReconstructionTrainingStrategy, strategy_class=None)
    )


def test_channel_guard_defers_to_the_strategy_capability_not_the_config_string():
    """The skip is keyed on the class, so an arm that names its strategy only by
    ``training_mode`` (``strategy_class`` unset) is not rejected."""
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    class _OwnInput(ReconstructionTrainingStrategy):
        synthesises_model_input = True

    assert _guarded_train_step(_OwnInput, strategy_class=None) is None


def test_a_marker_substring_in_strategy_class_no_longer_skips_the_guard():
    """Planted violation for the retired substring allow-list: naming a VF module
    in the config string must not switch the guard off for a pass-through class."""
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    exc = _guarded_train_step(
        ReconstructionTrainingStrategy,
        strategy_class="x.virtual_fiducial_strategy.ConcreteVirtualFiducialStrategy",
    )
    assert _is_domain_mismatch(exc)


@pytest.mark.parametrize(
    ("module", "cls_name"),
    [
        ("virtual_fiducial_strategy", "ConcreteVirtualFiducialStrategy"),
        ("ib_vf_strategy", "IBVFTrainingStrategy"),
        ("motion_meta_strategy", "ConcreteMotionMetaTrainingStrategy"),
        ("vf_admm_strategy", "ConcreteVFADMMStrategy"),
        ("distillation_strategy", "ConcreteDistillationStrategy"),
        ("vf_consistency_distillation_strategy", "VFConsistencyDistillationStrategy"),
    ],
)
def test_strategies_that_synthesise_their_input_declare_it(module, cls_name):
    import importlib

    mod = importlib.import_module(f"spectramr.infrastructure.training.strategies.{module}")
    assert getattr(mod, cls_name).synthesises_model_input is True


def test_every_class_the_retired_substrings_matched_declares_the_capability():
    """The retired allow-list matched by substring, so it also covered classes it
    never named (``distillation_strategy`` is inside
    ``vf_consistency_distillation_strategy``); each of those must now declare it."""
    import importlib

    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    retired = (
        "virtual_fiducial_strategy",
        "motion_meta_strategy",
        "vf_admm_strategy",
        "ib_vf_strategy",
        "distillation_strategy",
    )
    matched = {
        path
        for path in TrainingStrategyFactory.STRATEGY_CLASS_PATHS.values()
        if any(m in path for m in retired)
    }
    assert matched
    undeclared = []
    for path in sorted(matched):
        module, _, name = path.rpartition(".")
        cls = getattr(importlib.import_module(module), name)
        if not cls.synthesises_model_input:
            undeclared.append(path)
    assert not undeclared, undeclared


# --- prepare stage: input/target compression follows the loader's marker ------


def _first_steps_log_keys(batch_markers: dict) -> set[str]:
    """Drive ``train_step`` under a trace; return the prepared tensors marked log-compressed."""
    import types

    import torch
    from torch import nn

    from spectramr.core import snapshot_trace as snap
    from spectramr.infrastructure.training.snapshot.policy import ViewPolicy
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    st = object.__new__(ReconstructionTrainingStrategy)
    st.config = types.SimpleNamespace(
        model=types.SimpleNamespace(model_type="configurable_unet", in_channels=2, out_channels=2),
        training=types.SimpleNamespace(strategy_class=None),
    )
    st.adapter_chains = {}
    st.env = types.SimpleNamespace(discriminator=None, generator=nn.Conv2d(2, 2, 1), opt_g=None)
    st._prepare_model_input = lambda x: x
    st._snapshot_view_policy = ViewPolicy(log_scaled=True)
    st.device = torch.device("cpu")
    inp, tgt = torch.rand(1, 2, 8, 8), torch.rand(1, 2, 8, 8)
    batch = {"input": inp, "target": tgt, **batch_markers}
    trace = snap.SnapshotTrace(phase="train", step=1)
    with snap.active(trace):
        st.train_step(batch, epoch=0, input_batch=inp, target_batch=tgt, iteration=1)
    (stage,) = [s for s in trace.stages if s.name == "input_prepared"]
    return {k for k, v in stage.views.items() if v.log_scaled}


def test_first_steps_decompresses_a_loader_normalized_batch():
    import torch

    keys = _first_steps_log_keys(
        {"kspace_normalized": torch.tensor([True]), "kspace_scale": torch.tensor([224.4])}
    )
    assert keys == {"input_prepared", "target"}


def test_first_steps_leaves_a_raw_batch_alone():
    import torch

    assert _first_steps_log_keys({}) == set()
    assert _first_steps_log_keys({"kspace_normalized": torch.tensor([False])}) == set()


class TestDeclaredPreLossTargetOwner:
    """A declared pre_loss_target must be applied by the strategy's train path."""

    @staticmethod
    def _instance(cls: type) -> BaseTrainingStrategy:
        return object.__new__(cls)

    def test_base_train_step_applies_the_declared_chain(self) -> None:
        class Plain(BaseTrainingStrategy):
            pass

        assert self._instance(Plain).applies_declared_target_chain()

    def test_override_without_the_flag_is_refused(self) -> None:
        class Silent(BaseTrainingStrategy):
            def train_step(self, *args, **kwargs):  # planted: never applies the chain
                return []

        assert not self._instance(Silent).applies_declared_target_chain()

    def test_override_that_applies_the_chain_is_accepted(self) -> None:
        class Applies(BaseTrainingStrategy):
            applies_pre_loss_target = True

            def train_step(self, *args, **kwargs):
                return []

        assert self._instance(Applies).applies_declared_target_chain()


def test_a_subclass_overriding_train_step_does_not_inherit_the_flag() -> None:
    class Applies(BaseTrainingStrategy):
        applies_pre_loss_target = True

        def train_step(self, *args, **kwargs):
            return []

    class Child(Applies):  # planted: overrides train_step without applying the chain
        def train_step(self, *args, **kwargs):
            return []

    assert not TestDeclaredPreLossTargetOwner._instance(Child).applies_declared_target_chain()


class TestDeclaredPostModelOwner:
    """A declared post_model must be applied wherever the generator output leaves."""

    @staticmethod
    def _instance(cls: type) -> BaseTrainingStrategy:
        return object.__new__(cls)

    def test_base_alone_does_not_apply_post_model(self) -> None:
        class Plain(BaseTrainingStrategy):
            pass

        assert not self._instance(Plain).applies_declared_post_model()

    def test_a_loss_step_override_without_the_flag_is_refused(self) -> None:
        from spectramr.infrastructure.training.strategies.reconstruction import (
            ReconstructionTrainingStrategy,
        )

        class Silent(ReconstructionTrainingStrategy):
            def _compute_losses_impl(self, *args, **kwargs):  # planted: drops the chain
                return {}

        assert not self._instance(Silent).applies_declared_post_model()

    def test_a_validation_override_without_the_flag_is_refused(self) -> None:
        from spectramr.infrastructure.training.strategies.reconstruction import (
            ReconstructionTrainingStrategy,
        )

        class Silent(ReconstructionTrainingStrategy):
            def validation_step(self, *args, **kwargs):  # planted: drops the chain
                return {}

        assert not self._instance(Silent).applies_declared_post_model()

    def test_construction_refuses_a_strategy_that_would_drop_the_chain(self) -> None:
        import types

        from spectramr.config.schemas.adapters import AdaptersConfigSchema

        class Silent(BaseTrainingStrategy):
            pass

        st = object.__new__(Silent)
        st.config = types.SimpleNamespace(
            adapters=AdaptersConfigSchema(post_model=[{"name": "ifft_kspace_to_image"}])
        )
        with pytest.raises(ValueError, match=r"adapters\.post_model"):
            st._build_adapter_chains()


class TestOneOwnerOfTheTargetConversion:
    """A strategy that converts the loader target itself refuses a chain that would do it again."""

    @staticmethod
    def _strategy(converts: bool, hook: str = "pre_loss_target") -> BaseTrainingStrategy:
        import types

        from spectramr.config.schemas.adapters import AdaptersConfigSchema

        class Converting(BaseTrainingStrategy):
            @classmethod
            def converts_loader_target(cls, config: object) -> bool:
                return converts

            def validation_step(self, *args, **kwargs):
                return {}

        st = object.__new__(Converting)
        st.config = types.SimpleNamespace(
            adapters=AdaptersConfigSchema(**{hook: [{"name": "ifft_kspace_to_image"}]})
        )
        return st

    def test_a_declared_target_chain_is_refused(self) -> None:
        with pytest.raises(ValueError, match="converts the loader's target itself"):
            self._strategy(converts=True)._build_adapter_chains()

    def test_the_chain_stands_where_the_strategy_does_not_convert(self) -> None:
        st = self._strategy(converts=False)
        st._build_adapter_chains()
        assert st.adapter_chains["pre_loss_target"]

    def test_an_input_chain_is_not_the_targets_business(self) -> None:
        self._strategy(converts=True, hook="pre_model")._build_adapter_chains()

    def test_the_double_transform_the_refusal_prevents(self) -> None:
        """The chained target, converted again by the strategy, is not the image."""
        from spectramr.infrastructure.builders.leaf.adapter_builders import apply_pre_loss_target
        from spectramr.infrastructure.physics.fft_ops import fft2c, ifft2c

        image = torch.randn(1, 4, 16, 16, dtype=torch.complex64)
        kspace = fft2c(image)
        st = self._strategy(converts=False)
        st._build_adapter_chains()
        chained = apply_pre_loss_target(st.adapter_chains, kspace)
        torch.testing.assert_close(ifft2c(kspace), image, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(ifft2c(chained), image, atol=1e-3)


class TestADeclaredInputChainIsAppliedInTraining:
    """A ``train_step`` override that never applies ``pre_model`` refuses the declaration."""

    @staticmethod
    def _build(cls: type) -> BaseTrainingStrategy:
        import types

        from spectramr.config.schemas.adapters import AdaptersConfigSchema

        st = object.__new__(cls)
        st.config = types.SimpleNamespace(
            adapters=AdaptersConfigSchema(pre_model=[{"name": "magnitude_from_complex"}])
        )
        st._build_adapter_chains()
        return st

    def test_an_override_that_drops_the_chain_is_refused(self) -> None:
        class Drops(BaseTrainingStrategy):
            def train_step(self, *args, **kwargs):  # planted: never applies the chain
                return []

            def validation_step(self, *args, **kwargs):
                return {}

        with pytest.raises(ValueError, match=r"declares adapters\.pre_model but overrides"):
            self._build(Drops)

    def test_the_gan_family_is_such_an_override(self) -> None:
        from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy

        assert not object.__new__(GANTrainingStrategy).applies_declared_input_chain()

    @pytest.mark.parametrize("flag", ["applies_pre_model", "delegates_to_base_train_step"])
    def test_an_override_that_states_it_applies_the_chain_stands(self, flag) -> None:
        body = {
            "train_step": lambda self, *a, **k: [],
            "validation_step": lambda self, *a, **k: {},
            flag: True,
        }
        st = self._build(type("Applies", (BaseTrainingStrategy,), body))
        assert st.adapter_chains["pre_model"]

    def test_the_diffusion_strategy_delegates_and_says_so(self) -> None:
        from spectramr.infrastructure.training.strategies.diffusion import (
            DiffusionTrainingStrategy,
        )

        assert object.__new__(DiffusionTrainingStrategy).applies_declared_input_chain()


class TestAnInverseFftIsNotChainedOntoAnImage:
    """A chain that opens with the inverse FFT is refused where the loader serves images."""

    @staticmethod
    def _strategy(dataset_type: str, coil_mode: str, hook: str) -> BaseTrainingStrategy:
        import types

        from spectramr.config.schemas.adapters import AdaptersConfigSchema

        class Plain(BaseTrainingStrategy):
            pass

        st = object.__new__(Plain)
        st.config = types.SimpleNamespace(
            adapters=AdaptersConfigSchema(
                **{hook: [{"name": "ifft_kspace_to_image"}, {"name": "magnitude_from_complex"}]}
            ),
            data=types.SimpleNamespace(
                dataset_type=dataset_type, coils=types.SimpleNamespace(processing_mode=coil_mode)
            ),
        )
        return st

    @pytest.mark.parametrize("hook", ["pre_model", "pre_loss_target"])
    @pytest.mark.parametrize(
        ("dataset_type", "coil_mode"),
        [("kspace", "rss_image"), ("nifti_paired", "rss"), ("oracle_bssfp", "none")],
    )
    def test_the_step_is_refused_on_an_image_loader(self, hook, dataset_type, coil_mode) -> None:
        with pytest.raises(ValueError, match="would inverse-transform an image"):
            self._strategy(dataset_type, coil_mode, hook)._build_adapter_chains()

    @pytest.mark.parametrize(
        ("dataset_type", "coil_mode"), [("kspace", "svd"), ("synthetic", "none")]
    )
    def test_the_step_stands_on_kspace_and_on_unannotated_types(
        self, dataset_type, coil_mode
    ) -> None:
        st = self._strategy(dataset_type, coil_mode, "pre_loss_target")
        st._build_adapter_chains()
        assert st.adapter_chains["pre_loss_target"]


def _arms_inverting_an_image(paths) -> list[str]:
    """Arms whose pre_model / pre_loss_target chain opens with an inverse FFT of an image."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.utils.domain_inference import (
        loader_serves_only_images,
    )

    bad = []
    for path in paths:
        config = TrainingSettings.from_yaml(path)
        for hook in ("pre_model", "pre_loss_target"):
            chain = getattr(config.adapters, hook, None) or []
            if chain and chain[0].name == "ifft_kspace_to_image" and loader_serves_only_images(
                config
            ):
                bad.append(path.name)
    return bad


def test_no_arm_opens_a_chain_with_an_inverse_fft_of_an_image(tmp_path) -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[5] / "experiments" / "inprogress"
    arm = root / "vae_latent" / "experiment_124_conditional_continual_vae.yaml"
    assert _arms_inverting_an_image([arm]) == []
    planted = tmp_path / "planted.yaml"
    planted.write_text(
        arm.read_text().replace(
            "    - name: magnitude_from_complex",
            "    - name: ifft_kspace_to_image\n    - name: magnitude_from_complex",
        )
    )
    assert _arms_inverting_an_image([planted]) == ["planted.yaml"]


def test_the_oracle_bssfp_arms_do_not_inverse_transform_their_image_stack() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[5] / "experiments" / "inprogress" / "vf"
    arms = tracked_yamls(root, "exp_vf_29_bssfp_b0_oracle_pathA*_v2.yaml", recursive=False)
    assert len(arms) == 2
    assert _arms_inverting_an_image(arms) == []


def _arms_chaining_a_target_their_strategy_converts(paths) -> list[str]:
    """Arms whose declared pre_loss_target their strategy would transform a second time."""
    from spectramr.config.settings import TrainingSettings
    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    factory, bad = TrainingStrategyFactory(), []
    for path in paths:
        config = TrainingSettings.from_yaml(path)
        if not getattr(config.adapters, "pre_loss_target", None):
            continue
        if factory.get_strategy_class(config).converts_loader_target(config):
            bad.append(path.name)
    return bad


_CONVERTING_STRATEGY_MARKERS = (
    "ConcreteVirtualFiducialStrategy",
    "IBVFTrainingStrategy",
    "ConcreteVFADMMStrategy",
    "ConcreteMultiAcquisitionStrategy",
    "ConcreteMotionMetaTrainingStrategy",
    "ConcreteDistillationStrategy",
    "SpectraTestTimeAdaptationStrategy",
)


def test_no_arm_chains_a_target_its_strategy_converts() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[5] / "experiments"
    paths = [
        path
        for tree in ("active", "inprogress")
        for path in tracked_yamls(root / tree)
        if "pre_loss_target:" in (text := path.read_text())
        and any(marker in text for marker in _CONVERTING_STRATEGY_MARKERS)
    ]
    assert paths, "the guard must scan the arms that keep a chain on these strategies"
    assert _arms_chaining_a_target_their_strategy_converts(paths) == []


def test_the_target_conversion_guard_flags_a_planted_arm(tmp_path) -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[5] / "experiments" / "inprogress" / "vf"
    planted = tmp_path / "planted.yaml"
    planted.write_text(
        (root / "exp_vf_02_psf_deconvolution_v2.yaml").read_text()
        + "\nadapters:\n  pre_loss_target:\n  - name: ifft_kspace_to_image\n"
    )
    assert _arms_chaining_a_target_their_strategy_converts([planted]) == ["planted.yaml"]


def _post_model_arms_on_strategies_that_drop_it(docs: dict[str, dict]) -> list[str]:
    """Arms whose declared post_model chain their resolved strategy would never apply."""
    import importlib

    from spectramr.infrastructure.training.strategy_factory import TrainingStrategyFactory

    bad = []
    for path, doc in docs.items():
        if not ((doc.get("adapters") or {}).get("post_model")):
            continue
        training = doc.get("training") or {}
        key = training.get("strategy_class") or training.get("training_mode")
        dotted = TrainingStrategyFactory.STRATEGY_CLASS_PATHS.get(key, key)
        module, _, name = str(dotted).rpartition(".")
        cls = getattr(importlib.import_module(module), name)
        if not object.__new__(cls).applies_declared_post_model():
            bad.append(f"{path} ({name})")
    return bad


def test_every_post_model_arm_runs_on_a_strategy_that_applies_it() -> None:
    from pathlib import Path

    import yaml

    root = Path(__file__).resolve().parents[5] / "experiments"
    docs = {}
    for path in tracked_yamls(root):
        # run outputs under experiments/results/ are copies of arms, not arms
        if "results" in path.relative_to(root).parts:
            continue
        text = path.read_text()
        if "post_model:" in text:
            docs[str(path.relative_to(root))] = yaml.safe_load(text)
    assert _post_model_arms_on_strategies_that_drop_it(docs) == []


def test_the_post_model_corpus_guard_flags_a_planted_arm() -> None:
    planted = {
        "planted.yaml": {
            "training": {
                "strategy_class": "spectramr.infrastructure.training.strategies.diffusion."
                "DiffusionTrainingStrategy"
            },
            "adapters": {"post_model": [{"name": "ifft_kspace_to_image"}]},
        }
    }
    assert _post_model_arms_on_strategies_that_drop_it(planted) == [
        "planted.yaml (DiffusionTrainingStrategy)"
    ]


def _prepared_strategy(tmp_path, domain, chains=None, converted=None):
    strategy = _bare_strategy(tmp_path)
    strategy._input_converted_to_image = (domain == "image") if converted is None else converted
    strategy.adapter_chains = chains or {}
    return strategy


def test_image_domain_prepared_input_renders_as_an_image(monkeypatch, tmp_path):
    """A baseline that IFFTs the loader's k-space must not have it IFFT'd again.

    The 2026-11-07 baseline_{cdiffmr,fdb,shen2024} snapshots rendered
    ``input_prepared`` as a black spectrum with a centre dot: the canonical
    k-space claim sent the already-image tensor through a second ``ifft2c``.
    """
    from types import SimpleNamespace

    from spectramr.infrastructure.training.snapshot.render import render_image_preview
    from spectramr.infrastructure.training.utils import domain_inference as di

    monkeypatch.setattr(di, "needs_ifft_for_visualization", lambda _cfg: (False, True))
    strategy = _prepared_strategy(tmp_path, "image")
    strategy.config = SimpleNamespace(data=SimpleNamespace(processing=DataProcessingConfigSchema()))
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing="ij")
    disc = ((xx**2 + yy**2) < 0.5).float()
    image = torch.stack([disc, torch.zeros_like(disc)]).unsqueeze(0)  # real-stacked (R, I)
    view = strategy._snapshot_views(
        {"input_prepared": image}, image_keys=strategy._prepared_image_keys()
    )["input_prepared"]
    out = render_image_preview(image, in_kspace=view.kspace, authoritative=view.authoritative)
    # A disc keeps about half its pixels bright; a spectrum is one bright centre bin.
    assert (out > 0.5).float().mean() > 0.3


def test_prepared_image_keys_follow_the_recorded_domain(tmp_path):
    assert _prepared_strategy(tmp_path, "image")._prepared_image_keys() == {"input_prepared"}
    assert _prepared_strategy(tmp_path, "kspace")._prepared_image_keys() == set()
    assert _prepared_strategy(tmp_path, None)._prepared_image_keys() == set()


def test_untouched_kspace_under_an_image_model_is_not_claimed_as_an_image(tmp_path):
    """The declared domain is "image" for real-stacked k-space the preparation passed through."""
    strategy = _prepared_strategy(tmp_path, "image", converted=False)
    assert strategy._prepared_image_keys() == set()


def test_a_pre_model_adapter_withdraws_the_image_claim(tmp_path):
    chains = {"pre_model": [object()]}
    assert _prepared_strategy(tmp_path, "image", chains)._prepared_image_keys() == set()



def _adapters(spec: dict):
    from spectramr.config.schemas.adapters import AdaptersConfigSchema

    return AdaptersConfigSchema.model_validate(spec)


def test_cycle_bloch_refuses_a_pre_model_chain_its_train_step_never_applies() -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.cycle_bloch_strategy import (
        CycleBlochStrategy,
    )

    st = object.__new__(CycleBlochStrategy)
    st.config = SimpleNamespace(adapters=_adapters({"pre_model": [{"name": "fft_image_to_kspace"}]}))
    with pytest.raises(ValueError, match="overrides train_step without applying it"):
        st._build_adapter_chains()


def test_cycle_bloch_validates_the_raw_pair_under_a_declared_target_chain() -> None:
    """The chain belongs to the cycle's measured ULF: G sees the raw input, graded on the raw target."""
    from types import SimpleNamespace

    from spectramr.infrastructure.training.loop_state import LoopState

    from spectramr.infrastructure.training.strategies.cycle_bloch_strategy import (
        CycleBlochStrategy,
    )

    st = object.__new__(CycleBlochStrategy)
    st.config = SimpleNamespace(
        adapters=_adapters({"pre_loss_target": [{"name": "magnitude_from_complex"}]}),
        validation=None,
    )
    st._build_adapter_chains()
    assert len(st.adapter_chains["pre_loss_target"]) == 1

    seen = {}
    st.loop_state = LoopState()
    # CycleBloch has no prediction-based hook: val_loss is its own objective, via the owner.
    st._compute_losses = lambda *a, **k: ({"g_total_loss": torch.tensor(0.75)}, {})
    st.env = SimpleNamespace(generator=torch.nn.Identity())
    st.device = torch.device("cpu")
    st._validation_computer = SimpleNamespace(get_metric_names=lambda: ["psnr"])
    st._validation_generator_forward = lambda x, batch_idx=None: seen.setdefault("input", x)
    st._score_validation_output = lambda out, tgt: seen.setdefault("target", tgt) is None or {}
    x, y = torch.rand(1, 2, 4, 4), torch.rand(1, 2, 4, 4)
    out = st.validation_step(x, y)
    assert torch.equal(seen["input"], x) and torch.equal(seen["target"], y)
    assert float(out["val_loss"]) == 0.75


@pytest.mark.parametrize(
    "module, class_name",
    [
        ("sfc_conformal_kspace_strategies", "ConformalDiffusionReconStrategy"),
        ("mrf_kspace_strategies", "RiemannianMRFDiffusionStrategy"),
        ("physics_equivariant_ssl_strategy", "PhysicsEquivariantSSLStrategy"),
    ],
)
def test_generator_call_unlike_the_default_refuses_declared_chain(module: str, class_name: str) -> None:
    """Their training generator call is not the default validation's, so chains alone won't do."""
    import importlib
    from types import SimpleNamespace

    cls = getattr(importlib.import_module(f"spectramr.infrastructure.training.strategies.{module}"), class_name)
    st = object.__new__(cls)
    st.config = SimpleNamespace(adapters=_adapters({"pre_model": [{"name": "ifft_kspace_to_image"}]}))
    with pytest.raises(ValueError, match="would not grade what training fits"):
        st._build_adapter_chains()


@pytest.mark.parametrize(
    "module, class_name",
    [
        ("operator_id_bch_strategy", "OperatorIdBCHTrainingStrategy"),
        ("teichmuller_cold_diffusion_strategy", "TeichmullerColdDiffusionStrategy"),
        ("fmri_surface_strategies", "HRFManifoldDiffusionStrategy"),
        ("fmri_surface_strategies", "RiemannianDFCDiffusionStrategy"),
    ],
)
def test_own_validation_applying_the_declared_chains_is_accepted(module: str, class_name: str) -> None:
    """Their own validation_step applies the chains train_step does, so the declaration stands."""
    import importlib
    from types import SimpleNamespace

    cls = getattr(importlib.import_module(f"spectramr.infrastructure.training.strategies.{module}"), class_name)
    st = object.__new__(cls)
    st.config = SimpleNamespace(adapters=_adapters({"pre_model": [{"name": "ifft_kspace_to_image"}]}))
    st._build_adapter_chains()
    assert len(st.adapter_chains["pre_model"]) == 1
    assert _validation_step_applies_the_chains(cls)


def _validation_step_applies_the_chains(cls: type) -> bool:
    """The class's own ``validation_step`` reaches the chain owner, not just a declaration flag."""
    import inspect

    return "_validation_chained_" in inspect.getsource(cls.validation_step)


def test_a_validation_step_that_stops_applying_the_chains_is_detected() -> None:
    from spectramr.infrastructure.training.strategies.fmri_surface_strategies import (
        HRFManifoldDiffusionStrategy,
    )

    class Stopped(HRFManifoldDiffusionStrategy):  # planted: validation drops the chain call
        def validation_step(self, input_batch, target_batch, **kwargs):
            return {}

    assert not _validation_step_applies_the_chains(Stopped)
    assert _validation_step_applies_the_chains(HRFManifoldDiffusionStrategy)


def test_base_train_step_strategy_builds_declared_input_chain() -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.sfc_conformal_kspace_strategies import (
        AdaptiveSFCHSSCStrategy,
    )

    st = object.__new__(AdaptiveSFCHSSCStrategy)
    st.config = SimpleNamespace(adapters=_adapters({"pre_model": [{"name": "ifft_kspace_to_image"}]}))
    st._build_adapter_chains()
    assert len(st.adapter_chains["pre_model"]) == 1


def _dc_stub(enabled: object, generator: object) -> object:
    from types import SimpleNamespace

    block = SimpleNamespace(enabled=enabled)
    return SimpleNamespace(
        config=SimpleNamespace(physics=SimpleNamespace(data_consistency=block)),
        env=SimpleNamespace(generator=generator),
    )


def _plain_generator() -> object:
    import torch

    return torch.nn.Conv2d(1, 1, 1)


def test_base_refuses_declared_data_consistency_nothing_applies() -> None:
    """Every family reaches the refusal, not only the reconstruction strategies."""
    from spectramr.domain.exceptions import ConfigurationError

    stub = _dc_stub(True, _plain_generator())
    with pytest.raises(ConfigurationError, match="builds no data-consistency operator"):
        BaseTrainingStrategy._refuse_unconsumed_data_consistency(stub)


def test_base_accepts_disabled_or_consumed_data_consistency() -> None:
    BaseTrainingStrategy._refuse_unconsumed_data_consistency(_dc_stub(False, _plain_generator()))
    owner = _plain_generator()
    owner.dc_layer = _plain_generator()
    BaseTrainingStrategy._refuse_unconsumed_data_consistency(_dc_stub(True, owner))


def test_base_does_not_read_a_truthy_test_double_as_a_declared_flag() -> None:
    from unittest.mock import MagicMock

    BaseTrainingStrategy._refuse_unconsumed_data_consistency(
        _dc_stub(MagicMock(), _plain_generator())
    )


def _r1_stub(losses: dict, *, applies: bool = False) -> object:
    from types import SimpleNamespace

    from spectramr.config.schemas.loss import LossConfigSchema

    cls = type("PlantedStrategy", (), {"applies_r1": applies})
    stub = cls()
    stub.config = SimpleNamespace(losses=LossConfigSchema.model_validate(losses))
    return stub


@pytest.mark.parametrize(
    "losses",
    [
        {"gan": {"enable_r1": True, "lambda_r1": 1.0}},
        {"policy": {"output_domain": "image"}, "image_losses": [{"name": "r1_regularization", "weight": 10.0}]},
    ],
)
def test_base_refuses_an_r1_request_the_strategy_never_applies(losses: dict) -> None:
    from spectramr.domain.exceptions import ConfigurationError

    with pytest.raises(ConfigurationError, match="PlantedStrategy never applies R1"):
        BaseTrainingStrategy._refuse_unapplied_r1(_r1_stub(losses))


def test_base_accepts_r1_when_applied_or_not_requested() -> None:
    from unittest.mock import MagicMock

    requested = {"gan": {"enable_r1": True, "lambda_r1": 1.0}}
    BaseTrainingStrategy._refuse_unapplied_r1(_r1_stub(requested, applies=True))
    BaseTrainingStrategy._refuse_unapplied_r1(_r1_stub({"gan": {"enable_r1": False}}))
    double = _r1_stub({})
    double.config = MagicMock()
    BaseTrainingStrategy._refuse_unapplied_r1(double)


def test_base_declares_that_r1_is_not_applied_by_default() -> None:
    assert BaseTrainingStrategy.applies_r1 is False


def test_a_subclass_that_overrides_train_step_does_not_inherit_the_r1_declaration() -> None:
    from types import SimpleNamespace

    from spectramr.config.schemas.loss import LossConfigSchema
    from spectramr.domain.exceptions import ConfigurationError

    class Applies:
        applies_r1 = True

        def train_step(self) -> None: ...

    class SameStep(Applies):
        pass

    class OwnStep(Applies):
        def train_step(self) -> None: ...

    losses = LossConfigSchema.model_validate({"gan": {"enable_r1": True, "lambda_r1": 1.0}})
    for cls in (SameStep, OwnStep):
        cls.config = SimpleNamespace(losses=losses)
    BaseTrainingStrategy._refuse_unapplied_r1(SameStep())
    with pytest.raises(ConfigurationError, match="OwnStep never applies R1"):
        BaseTrainingStrategy._refuse_unapplied_r1(OwnStep())


_CRITIC_KNOBS = [
    {"scale_critic_loss_by_lambda_adv": False},
    {"enable_r1": True, "r1_interval": 16, "r1_lazy_scaling": True},
]


def _critic_knob_stub(cls: type, gan: dict) -> object:
    from types import SimpleNamespace

    from spectramr.config.schemas.loss import LossConfigSchema

    stub = object.__new__(cls)
    stub.config = SimpleNamespace(losses=LossConfigSchema.model_validate({"gan": gan}))
    return stub


def _bespoke_critic_strategies() -> list[type]:
    from spectramr.infrastructure.training.strategies.cut_strategy import CUTTrainingStrategy
    from spectramr.infrastructure.training.strategies.cycle_bloch_strategy import CycleBlochStrategy
    from spectramr.infrastructure.training.strategies.cyclegan_strategy import (
        CycleGANTrainingStrategy,
    )
    from spectramr.infrastructure.training.strategies.domain_adaptation import (
        DomainAdaptationTrainingStrategy,
    )
    from spectramr.infrastructure.training.strategies.stargan_v2_strategy import (
        StarGANv2TrainingStrategy,
    )

    return [
        CUTTrainingStrategy,
        CycleBlochStrategy,
        CycleGANTrainingStrategy,
        DomainAdaptationTrainingStrategy,
        StarGANv2TrainingStrategy,
    ]


@pytest.mark.parametrize("gan", _CRITIC_KNOBS)
@pytest.mark.parametrize("index", range(5))
def test_a_strategy_with_its_own_critic_step_refuses_the_critic_loss_knobs(
    index: int, gan: dict
) -> None:
    from spectramr.domain.exceptions import ConfigurationError

    cls = _bespoke_critic_strategies()[index]
    with pytest.raises(ConfigurationError, match=f"{cls.__name__} does not read losses"):
        _critic_knob_stub(cls, gan)._refuse_unread_critic_knobs()
    _critic_knob_stub(cls, {})._refuse_unread_critic_knobs()


@pytest.mark.parametrize("gan", _CRITIC_KNOBS)
def test_strategies_on_the_shared_gan_loss_computer_accept_the_critic_loss_knobs(gan: dict) -> None:
    from spectramr.infrastructure.training.strategies.betavaegan_strategy import BetaVAEGANStrategy
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
    from spectramr.infrastructure.training.strategies.disentangled_strategy import (
        DisentangledTrainingStrategy,
    )
    from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy
    from spectramr.infrastructure.training.strategies.progressive_gan_strategy import (
        ProgressiveGANStrategy,
    )

    for cls in (
        GANTrainingStrategy,
        BetaVAEGANStrategy,
        ProgressiveGANStrategy,
        DiffusionTrainingStrategy,
        DisentangledTrainingStrategy,
    ):
        _critic_knob_stub(cls, gan)._refuse_unread_critic_knobs()


def test_a_subclass_with_its_own_train_step_does_not_inherit_the_critic_knob_reader() -> None:
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.gan import GANTrainingStrategy

    class OwnStep(GANTrainingStrategy):
        def train_step(self, *args: object, **kwargs: object) -> list:
            return []

    with pytest.raises(ConfigurationError, match="OwnStep does not read losses"):
        _critic_knob_stub(OwnStep, _CRITIC_KNOBS[0])._refuse_unread_critic_knobs()


# ── held-out levels: the __init__ refusal and validation_feeds_loaded_input ──


def _held_out_stub(cls: type, grid: list[float] | None) -> object:
    from types import SimpleNamespace

    from spectramr.config.schemas.validation import ValidationGatesConfigSchema

    stub = object.__new__(cls)
    gates = ValidationGatesConfigSchema(
        held_out_severity_eval=grid is not None, held_out_severity_grid=grid
    )
    stub.config = SimpleNamespace(
        validation=SimpleNamespace(gates=gates), model=SimpleNamespace(model_kwargs={})
    )
    return stub


def test_an_undeliverable_held_out_grid_is_refused_naming_class_and_key() -> None:
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.tto_strategy import ConcreteTTOStrategy

    with pytest.raises(
        ConfigurationError,
        match=r"^ConcreteTTOStrategy: validation\.gates\.held_out_severity_grid=\[2\.0\]",
    ):
        _held_out_stub(ConcreteTTOStrategy, [2.0])._refuse_undeliverable_held_out()
    _held_out_stub(ConcreteTTOStrategy, None)._refuse_undeliverable_held_out()


def test_the_held_out_refusal_ignores_a_config_double() -> None:
    from types import SimpleNamespace

    from spectramr.infrastructure.training.strategies.tto_strategy import ConcreteTTOStrategy

    stub = object.__new__(ConcreteTTOStrategy)
    gates = SimpleNamespace(held_out_severity_eval=True, held_out_severity_grid=[2.0])
    stub.config = SimpleNamespace(validation=SimpleNamespace(gates=gates))
    stub._refuse_undeliverable_held_out()


def test_init_runs_the_held_out_refusal_after_the_critic_knob_refusal() -> None:
    import inspect

    src = inspect.getsource(BaseTrainingStrategy.__init__)
    critic = src.index("self._refuse_unread_critic_knobs()")
    assert critic < src.index("self._refuse_undeliverable_held_out()")


def test_the_base_has_no_held_out_operator() -> None:
    from spectramr.config.schemas.enums import HeldOutLevelKind

    assert BaseTrainingStrategy.held_out_level_blocker(None, HeldOutLevelKind.SEVERITY) == (
        "BaseTrainingStrategy has no held-out severity operator"
    )
    with pytest.raises(NotImplementedError, match="no held-out acceleration operator"):
        BaseTrainingStrategy.held_out_level(
            object.__new__(BaseTrainingStrategy), HeldOutLevelKind.ACCELERATION, 2.0
        )


def test_validation_feeds_loaded_input_follows_the_validation_step_owner() -> None:
    from spectramr.infrastructure.training.strategies.diffusion import DiffusionTrainingStrategy
    assert BaseTrainingStrategy.validation_feeds_loaded_input is True
    assert DiffusionTrainingStrategy.validation_feeds_loaded_input is False

    class Declared(DiffusionTrainingStrategy):
        validation_feeds_loaded_input = True

    class Inherits(Declared):
        pass

    class OwnsStep(Declared):
        def validation_step(self, *args: object, **kwargs: object) -> dict:
            return {}

    assert Inherits.validation_feeds_loaded_input is True
    assert OwnsStep.validation_feeds_loaded_input is False


def test_the_held_out_refusal_fires_on_a_loaded_arm() -> None:
    from pathlib import Path

    from spectramr.config.settings import TrainingSettings
    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.strategies.tto_strategy import ConcreteTTOStrategy

    repo = Path(__file__).resolve().parents[5]
    settings = TrainingSettings.from_yaml(repo / "experiments/inprogress/vf/experiment_vf_tto_v2.yaml")
    gates = settings.validation.gates.model_copy(
        update={"held_out_severity_eval": True, "held_out_severity_grid": [2.0]}
    )
    validation = settings.validation.model_copy(update={"gates": gates})
    stub = object.__new__(ConcreteTTOStrategy)
    stub.config = settings.model_copy(update={"validation": validation})
    with pytest.raises(
        ConfigurationError,
        match=r"^ConcreteTTOStrategy: validation\.gates\.held_out_severity_grid=\[2\.0\]",
    ):
        stub._refuse_undeliverable_held_out()
    stub.config = settings
    stub._refuse_undeliverable_held_out()


def test_get_loss_weight_requires_the_live_iteration() -> None:
    """An omitted iteration used to resolve past every warm-up and skip it."""
    from types import SimpleNamespace

    import pytest

    from spectramr.config.schemas.loss import LossConfigSchema
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
    from spectramr.models.losses.weights import build_loss_weight_table

    cfg = LossConfigSchema(reconstruction={"lambda_l1": 3.0, "warmup_iterations": 100})
    s = object.__new__(BaseTrainingStrategy)
    s.__dict__["_loss_weight_table"] = build_loss_weight_table(cfg)
    s.config = SimpleNamespace(losses=cfg)
    with pytest.raises(TypeError, match="needs iteration="):
        s._get_loss_weight("l1", 0)
    assert s._get_loss_weight("l1", 0, iteration=10) == 0.0
    assert s._get_loss_weight("l1", 0, iteration=100) == 3.0


def test_both_weight_readers_refuse_an_undeclared_name() -> None:
    """Owner 2026-11-22: the live reader refuses a name declared nowhere, like the static one."""
    from types import SimpleNamespace

    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.loop_state import LoopState
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
    from tests.utils.weight_table_stub import weight_table

    s = object.__new__(BaseTrainingStrategy)
    s.__dict__["_loss_weight_table"] = weight_table({"l1": 2.0})
    s.config = SimpleNamespace(losses=None)
    s.loop_state = LoopState(iteration=5)
    with pytest.raises(ConfigurationError, match="declared nowhere"):
        s._get_loss_weight("b4_declared_nowhere", iteration=5)
    with pytest.raises(ConfigurationError, match="must be written"):
        s._live_loss_weight("b4_declared_nowhere")
    assert s._live_loss_weight("l1") == 2.0
    s.loop_state = LoopState(iteration=5, loss_weight_overrides={"b4_declared_nowhere": 0.5})
    assert s._live_loss_weight("b4_declared_nowhere") == 0.5  # a schedule supersedes the refusal


def test_the_live_reader_refuses_a_schema_default_and_takes_an_explicit_zero() -> None:
    """Owner 2026-11-22: inline terms must be written; a schema default no longer weighs 0.0 silently."""
    from types import SimpleNamespace

    from spectramr.domain.exceptions import ConfigurationError
    from spectramr.infrastructure.training.loop_state import LoopState
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy
    from spectramr.models.losses.weights import _schema_defaults
    from tests.utils.weight_table_stub import weight_table

    assert "ssim" in _schema_defaults()
    s = object.__new__(BaseTrainingStrategy)
    s.__dict__["_loss_weight_table"] = weight_table({"l1": 2.0})
    s.config = SimpleNamespace(losses=None)
    s.loop_state = LoopState(iteration=5)
    assert s._get_loss_weight("ssim", iteration=5) == _schema_defaults()["ssim"][1]  # static reader
    with pytest.raises(ConfigurationError, match="must be written"):
        s._live_loss_weight("ssim")
    assert not s._live_weight_is_declared("ssim")
    assert s._optional_live_weight("ssim") == 0.0  # the explicit skip of an optional term
    s.__dict__["_loss_weight_table"] = weight_table({"l1": 2.0, "ssim": 0.0})
    assert s._live_weight_is_declared("ssim")
    assert s._live_loss_weight("ssim") == 0.0  # an explicit 0 declares the term off
    s.__dict__["_loss_weight_table"] = weight_table({"l1": 2.0})
    s.loop_state = LoopState(iteration=5, loss_weight_overrides={"ssim": 0.25})
    assert s._live_loss_weight("ssim") == 0.25 == s._optional_live_weight("ssim")


def test_no_strategy_defines_the_retired_backward_hook() -> None:
    # The step executor owns backward/step; nothing ever called this hook.
    strategies = Path(__file__).resolve().parents[5] / "src/spectramr/infrastructure/training/strategies"
    offenders = [p.name for p in strategies.rglob("*.py") if "def _backward_and_step(" in p.read_text()]
    assert offenders == []
    assert not hasattr(BaseTrainingStrategy, "_backward_and_step")


def _width_guard_strategy(cls: type, model_type: str = "configurable_unet"):
    import types

    from spectramr.infrastructure.training.loop_state import LoopState

    st = object.__new__(cls)
    st.loop_state = LoopState()
    st.config = types.SimpleNamespace(
        model=types.SimpleNamespace(model_type=model_type, in_channels=1, out_channels=2),
        training=types.SimpleNamespace(strategy_class="reconstruction"),
    )
    st.adapter_chains = {}
    st.env = types.SimpleNamespace(
        discriminator=None, generator=torch.nn.Conv2d(1, 2, 3, padding=1), opt_g=None
    )
    st._prepare_model_input = lambda x: x
    st.device = torch.device("cpu")
    return st


def test_target_width_guard_raises_on_a_strategy_with_no_deferral() -> None:
    """The guard the audit's pre_loss_target_channel_resolution mirrors: 2-ch out, 1-ch target."""
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    st = _width_guard_strategy(ReconstructionTrainingStrategy)
    assert ReconstructionTrainingStrategy.target_width_guard_deferral(st.config) is None
    assert ReconstructionTrainingStrategy.reaches_base_width_guard()
    x, y = torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 8)
    with pytest.raises(ValueError, match=r"\[DomainMismatch\] Model outputs 2 channels"):
        st.train_step((x, y), epoch=0, input_batch=x, target_batch=y, iteration=1)


def test_target_width_guard_deferral_names_each_exemption() -> None:
    """The runtime end of a deferral is driven in test_heteroscedastic_ulf_strategy."""
    import types

    from spectramr.infrastructure.training.strategies.calibrated_qmap_strategy import (
        CalibratedQMapStrategy,
    )
    from spectramr.infrastructure.training.strategies.heteroscedastic_ulf_strategy import (
        HeteroscedasticULFStrategy,
    )
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )
    from spectramr.infrastructure.training.strategies.ssdu_strategy import (
        SSDUReconstructionStrategy,
    )

    cfg = types.SimpleNamespace(model=types.SimpleNamespace(model_type="configurable_unet"))
    evidential = types.SimpleNamespace(model=types.SimpleNamespace(model_type="evidential_unet"))
    assert ReconstructionTrainingStrategy.target_width_guard_deferral(cfg) is None
    assert "evidential_unet" in ReconstructionTrainingStrategy.target_width_guard_deferral(evidential)
    assert "predicts_distribution_params" in HeteroscedasticULFStrategy.target_width_guard_deferral(cfg)
    assert "renders_target_series" in CalibratedQMapStrategy.target_width_guard_deferral(cfg)
    assert "own model input" in SSDUReconstructionStrategy.target_width_guard_deferral(cfg)


def test_builds_own_model_input_reads_the_classmethod_once() -> None:
    import types

    from spectramr.infrastructure.training.strategies.kspace_inr_strategy import (
        KSpaceINRStrategy,
    )

    st = object.__new__(KSpaceINRStrategy)
    st.config = types.SimpleNamespace()
    assert KSpaceINRStrategy.builds_own_model_input_for(st.config) is True
    assert st.builds_own_model_input() is True
    assert vars(st)["_builds_own_model_input"] is True
    assert BaseTrainingStrategy.builds_own_model_input_for(st.config) is False


def test_target_width_guard_is_skipped_when_the_strategy_builds_its_own_input() -> None:
    """The guard compares nothing the model sees, so it never reads the target's width."""
    from spectramr.infrastructure.training.strategies.reconstruction import (
        ReconstructionTrainingStrategy,
    )

    st = _width_guard_strategy(ReconstructionTrainingStrategy)
    st._builds_own_model_input = True
    x, y = torch.rand(1, 1, 8, 8), torch.rand(1, 1, 8, 8)
    steps = st.train_step((x, y), epoch=0, input_batch=x, target_batch=y, iteration=1)
    assert steps


def test_a_strategy_that_skips_init_carries_no_parameter_penalty() -> None:
    from spectramr.infrastructure.training.strategies.base import BaseTrainingStrategy

    assert BaseTrainingStrategy._parameter_penalty is None


@pytest.mark.parametrize("reads_raw", [True, False])
def test_a_target_chain_is_refused_where_the_loss_reads_the_raw_batch(reads_raw) -> None:
    """The chain is applied to ``target_batch``, which such a loss never sees."""

    import types

    from spectramr.config.schemas.adapters import AdaptersConfigSchema

    class Reader(BaseTrainingStrategy):
        reads_raw_batch_target = reads_raw

        def _compute_losses_impl(self, *args, **kwargs):
            return {}

    st = object.__new__(Reader)
    chain = AdaptersConfigSchema(pre_loss_target=[{"name": "magnitude_from_complex"}])
    vars(st)["config"] = types.SimpleNamespace(adapters=chain, data=None)
    if reads_raw:
        with pytest.raises(ValueError, match="reads batch"):
            st._build_adapter_chains()
    else:
        st._build_adapter_chains()
        assert vars(st)["adapter_chains"]["pre_loss_target"]
