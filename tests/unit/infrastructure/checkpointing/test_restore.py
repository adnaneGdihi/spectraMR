"""weights(), read_part() and best_weights(): reading parts of a checkpoint back."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from spectramr.infrastructure.checkpointing import codecs, store
from spectramr.infrastructure.checkpointing.layout import CheckpointLayout
from spectramr.infrastructure.checkpointing.restore import (
    CheckpointPartMissingError,
    ZeroOverlapError,
    best_weights,
    read_op_state,
    read_part,
    weights,
)
from spectramr.infrastructure.logging.provenance import config_fingerprint
from spectramr.infrastructure.validation.resolved_config_writer import write_resolved_config
from spectramr.models.generators.kspace_horizon_stamp import HORIZON_KEY
from tests.fixtures.manifest_stub import stub_manifest
from tests.unit.infrastructure.checkpointing.conftest import (
    FakeEarlyStopping,
    FakeNativeAdapter,
    make_pipeline,
    native_runtime,
)
from tests.unit.infrastructure.checkpointing.test_horizon_evidence import (
    _config,
    _pipeline,
    _settings,
    _stamped,
)


@pytest.fixture(params=["pt", "safetensors"])
def written(request, tmp_path, run_state):
    state = run_state(request.param, role="best")
    (tmp_path / "checkpoints").mkdir()
    path = tmp_path / "checkpoints" / f"best.{request.param}"
    codecs.write(path, state)
    return path, state


def _fresh():
    return nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2))


def test_exact_loads_the_generator(written) -> None:
    path, state = written
    model = _fresh()
    report = weights(path, "generator", model, policy="exact")
    assert report.matched == report.total == 4
    for k, v in state["models"]["generator"].items():
        assert torch.equal(model.state_dict()[k], v)


def test_a_run_reference_selects_best(written) -> None:
    path, _ = written
    report = weights({"run_dir": str(path.parent.parent)}, "generator", _fresh(), policy="exact")
    assert report.source == path


def test_exact_refuses_a_different_architecture(written) -> None:
    path, _ = written
    grown = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2), nn.Linear(2, 2))
    with pytest.raises(RuntimeError):
        weights(path, "generator", grown, policy="exact")


def test_overlap_transfers_the_shared_trunk(written) -> None:
    path, state = written
    grown = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2), nn.Linear(2, 2))
    report = weights(path, "generator", grown, policy="overlap")
    assert (report.matched, report.total) == (4, 6)
    assert report.missing == ("3.bias", "3.weight")
    assert torch.equal(grown.state_dict()["0.weight"], state["models"]["generator"]["0.weight"])


def test_overlap_warns_which_tensors_stayed_at_initialisation(written, caplog) -> None:
    path, _ = written
    grown = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2), nn.Linear(2, 2))
    with caplog.at_level("WARNING"):
        weights(path, "generator", grown, policy="overlap")
        weights(path, "generator", _fresh(), policy="overlap")
    warned = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warned) == 1, "a complete load must stay silent"
    assert "3.bias" in warned[0] and "3.weight" in warned[0]


def test_overlap_with_nothing_in_common_raises(written) -> None:
    path, _ = written
    target = nn.Conv2d(1, 1, 3)
    with pytest.raises(ZeroOverlapError, match="zero parameter names") as info:
        weights(path, "generator", target, policy="overlap")
    # A ValueError, so callers that predate the subclass keep catching it.
    assert isinstance(info.value, ValueError)
    assert info.value.expected == len(target.state_dict())
    assert info.value.unexpected == len(read_part(path, "generator"))


def test_ema_and_stage_parts(written) -> None:
    path, state = written
    model = _fresh()
    weights(path, "ema", model, policy="exact")
    for k, v in state["ema"]["generator"].items():
        assert torch.equal(model.state_dict()[k], v)
    from tests.unit.infrastructure.checkpointing.conftest import Tied

    weights(path, "stage:tied", Tied(), policy="exact")


def test_missing_part_names_what_the_file_holds(written) -> None:
    path, _ = written
    with pytest.raises(CheckpointPartMissingError, match="generator"):
        weights(path, "discriminator", _fresh(), policy="exact")


def test_wrapper_prefixes_are_stripped(tmp_path, run_state) -> None:
    state = run_state("pt")
    state["models"]["generator"] = {
        f"_orig_mod.{k}": v for k, v in state["models"]["generator"].items()
    }
    path = tmp_path / "step_00000150.pt"
    codecs.write(path, state)
    assert weights(path, "generator", _fresh(), policy="exact").matched == 4


@pytest.mark.parametrize("policy", ["strict", "", None])
def test_unknown_policy_raises_before_reading(tmp_path, policy) -> None:
    with pytest.raises(ValueError, match="policy"):
        weights(tmp_path / "absent.pt", "generator", _fresh(), policy=policy)


def _best_file(tmp_path: Path, pipeline=None, parallel=None) -> Path:
    cfg = SimpleNamespace(checkpoint=SimpleNamespace(format="pt", keep_last_n=5))
    return store.save_best(
        pipeline or make_pipeline(),
        layout=CheckpointLayout.for_run(tmp_path),
        config=cfg,
        strategy=None,
        parallel=parallel,
        early_stopping=FakeEarlyStopping(),
        manifest=stub_manifest(),
        epoch=1,
        step=4,
        metric_name="val_psnr",
        metric_value=21.5,
    )


def test_read_part_returns_the_bare_state_dict(tmp_path: Path) -> None:
    assert set(read_part(_best_file(tmp_path), "generator")) == {"weight", "bias"}


def test_read_part_strips_wrapper_prefixes(tmp_path: Path) -> None:
    path = _best_file(tmp_path)
    state = codecs.read(path)
    state["models"]["generator"] = {
        f"module._orig_mod.{k}": v for k, v in state["models"]["generator"].items()
    }
    codecs.write(path, state)
    assert set(read_part(path, "generator")) == {"weight", "bias"}


def test_best_weights_restores_models_and_the_ema_shadow_with_its_counter(tmp_path: Path) -> None:
    saved = make_pipeline()
    path = _best_file(tmp_path, saved)
    live = make_pipeline()
    nn.init.zeros_(live.generator.weight)
    live.ema.num_updates = 0
    best_weights(path, live, parallel=None, strategy=None)
    assert torch.equal(live.generator.weight, saved.generator.weight)
    assert live.ema.num_updates == 1


def test_best_weights_leaves_optimizer_scheduler_scaler_and_rng_alone(tmp_path: Path) -> None:
    saved = make_pipeline(scaler=True)
    saved.scaler.scale(torch.ones(1))  # the scale is created lazily by the first scale()
    saved.scaler.update(1024.0)
    path = _best_file(tmp_path, saved)
    live = make_pipeline(scaler=True)
    live_scale = live.scaler.get_scale()
    live.optimizer_g.state.clear()
    live.scheduler_g.last_epoch = 1
    torch.manual_seed(9)
    expected = torch.rand(2)
    torch.manual_seed(9)
    best_weights(path, live, parallel=None, strategy=None)
    assert live.optimizer_g.state_dict()["state"] == {}
    assert live.scheduler_g.last_epoch == 1
    assert live.scaler.get_scale() == live_scale != 1024.0
    assert torch.equal(torch.rand(2), expected)


def test_best_weights_refuses_ema_on_without_a_best_shadow(tmp_path: Path) -> None:
    path = _best_file(tmp_path, make_pipeline(ema=False))
    with pytest.raises(RuntimeError, match="EMA is enabled"):
        best_weights(path, make_pipeline(), parallel=None, strategy=None)


def test_a_refused_best_restore_leaves_every_model_untouched(tmp_path: Path) -> None:
    """A refusal after a partial load would leave best weights beside the last shadow,
    while the loop reports the LAST weights; every check runs before any module moves."""
    path = _best_file(tmp_path, make_pipeline(ema=False))
    live = make_pipeline()
    nn.init.zeros_(live.generator.weight)
    before = {k: v.clone() for k, v in live.generator.state_dict().items()}
    with pytest.raises(RuntimeError, match="EMA is enabled"):
        best_weights(path, live, parallel=None, strategy=None)
    after = live.generator.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)


def test_a_refused_best_restore_never_enters_the_native_load(tmp_path: Path) -> None:
    native = FakeNativeAdapter(frozenset({"generator"}))
    path = _best_file(tmp_path, make_pipeline(ema=False))
    state = codecs.read(path)
    state["meta"]["native_tag"] = "best"
    codecs.write(path, state)
    with pytest.raises(RuntimeError, match="EMA is enabled"):
        best_weights(path, make_pipeline(), parallel=native_runtime(native), strategy=None)
    assert not getattr(native, "seen", None)


def test_best_weights_restores_engine_models_through_the_native_best_tag(tmp_path: Path) -> None:
    native = FakeNativeAdapter(frozenset({"generator"}))
    path = _best_file(tmp_path)
    state = codecs.read(path)
    state["meta"]["native_tag"] = "best"
    codecs.write(path, state)
    live = make_pipeline()
    nn.init.zeros_(live.generator.weight)
    best_weights(path, live, parallel=native_runtime(native), strategy=None)
    assert (native.seen["tag"], native.seen["module_only"]) == ("best", True)
    assert torch.count_nonzero(live.generator.weight) == 0  # the engine loaded it, not the payload


# A DeepSpeed best restore of a pre-stamp k-space run: the native load runs inside the
# horizon scope, so it is judged as a resume (tied to its record, never across ladders).
def _native_best(run: Path, T: int, on_load) -> tuple[Path, object]:
    """A DeepSpeed-style best checkpoint of a pre-stamp build, beside its launch record."""
    settings = _settings(T)
    run.mkdir(parents=True, exist_ok=True)
    write_resolved_config(run, settings, run_id="a")
    path = store.save_best(
        _pipeline(_stamped(T)),
        layout=CheckpointLayout.for_run(run),
        config=_config(),
        strategy=None,
        parallel=None,
        early_stopping=FakeEarlyStopping(),
        manifest=stub_manifest(config_fingerprint=config_fingerprint(settings)),
        epoch=1,
        step=4,
        metric_name="val_psnr",
        metric_value=20.0,
    )
    state = codecs.read(path)
    del state["models"]["generator"][HORIZON_KEY]
    state["meta"]["native_tag"] = "best"
    codecs.write(path, state)
    return path, native_runtime(FakeNativeAdapter(frozenset({"generator"}), on_load=on_load))


def _engine_load(path: Path, seen: dict):
    """The engine's module-only load: the generator's own ``load_state_dict``."""
    from spectramr.infrastructure.distributed.checkpoint_adapters import NativeLoadResult
    from spectramr.models.generators.kspace_horizon_stamp import _LOAD

    def on_load(*, models, **_kw):
        seen["scope"] = _LOAD.get()
        models["generator"].load_state_dict(codecs.read(path)["models"]["generator"])
        return NativeLoadResult({}, frozenset({"generator"}))

    return on_load


def _best_restore(run: Path, T: int, gen: nn.Module) -> dict:
    seen: dict = {}
    holder: dict = {}
    path, parallel = _native_best(run, T, lambda **kw: holder["fn"](**kw))
    holder["fn"] = _engine_load(path, seen)
    best_weights(path, _pipeline(gen), parallel=parallel, strategy=None)
    return seen


def test_a_native_best_restore_loads_inside_the_resume_scope(tmp_path):
    seen = _best_restore(tmp_path, 29, gen := _stamped(29))
    assert seen["scope"] is not None and seen["scope"].resume and seen["scope"].recorded == 29
    assert int(gen.state_dict()[HORIZON_KEY]) == 29


def test_a_native_best_restore_never_crosses_ladders_even_under_allow(tmp_path):
    with pytest.raises(Exception, match=r"T=29 ladder; this arm declares T=35.*never crosses"):
        _best_restore(tmp_path, 29, _stamped(35, cross="allow"))


# Schema 2: an absent manifest is refused by the codec (test_payload), so only a malformed one remains here.
def test_weights_refuses_a_malformed_manifest(written) -> None:
    path, state = written
    state["meta"]["manifest"] = {"run": {}, "data": {}}
    codecs.write(path, state)
    with pytest.raises(ValueError, match=r"manifest\.run\.config_fingerprint"):
        weights(path, "generator", _fresh(), policy="exact")


def test_read_certificates_section_returns_the_manifest_certificates_or_empty(tmp_path) -> None:
    from spectramr.infrastructure.checkpointing import codecs
    from spectramr.infrastructure.checkpointing.restore import read_certificates_section
    from tests.fixtures.calibration_cohort import Scale
    from tests.unit.infrastructure.checkpoint_ops._calibration_support import source_of

    state = source_of(Scale(0.0))
    codecs.write(tmp_path / "plain.pt", state)
    assert read_certificates_section(tmp_path / "plain.pt") == {}
    state["meta"]["manifest"]["certificates"] = {"r2_chd": {"threshold": 0.5}}
    codecs.write(tmp_path / "with.pt", state)
    assert read_certificates_section(tmp_path / "with.pt") == {"r2_chd": {"threshold": 0.5}}


def test_read_op_state_returns_the_record_and_names_file_and_holdings_when_absent(tmp_path) -> None:
    from tests.unit.infrastructure.training._anchor_support import write_parent

    model = nn.Linear(2, 1)
    with_fisher = write_parent(tmp_path / "a", model, fisher=2.0)
    assert set(read_op_state(with_fisher, "fisher_diagonal")) == {"diag", "num_samples"}
    with pytest.raises(CheckpointPartMissingError, match=r"step_00000010.*'swa'.*\['fisher_diagonal'\]"):
        read_op_state(with_fisher, "swa")


def test_read_op_state_refuses_an_operation_run_on_another_part_than_the_caller_loads(tmp_path) -> None:
    from tests.unit.infrastructure.training._anchor_support import write_parent

    path = write_parent(tmp_path, nn.Linear(2, 1), fisher=1.0)
    state = codecs.read(path)
    state["meta"]["manifest"]["lifecycle"]["released_part"] = "ema"
    codecs.write(path, state)
    with pytest.raises(ValueError, match="computed on part 'ema'"):
        read_op_state(path, "fisher_diagonal", loaded_part="generator")
