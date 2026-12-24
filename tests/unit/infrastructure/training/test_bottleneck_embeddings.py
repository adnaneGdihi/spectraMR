"""Bottleneck embedding capture: rows, alignment, hook windows and the loud disables."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from spectramr.config.schemas.logging_diagnostics import LoggingDiagnosticsConfigSchema
from spectramr.infrastructure.training.bottleneck_embeddings import (
    BottleneckEmbeddings,
    embeddings_for,
)
from spectramr.models.interfaces.bottleneck import BottleneckNotDeclaredError


class _Toy(nn.Module):
    """Calls its bottleneck ``k`` times on ``x + t``; the last call sees ``x + k - 1``."""

    def __init__(self, k: int = 1, fold: int = 1) -> None:
        super().__init__()
        self.mid = nn.Identity()
        self.k, self.fold = k, fold

    def bottleneck_module(self) -> nn.Module:
        return self.mid

    def bottleneck_layout(self) -> str:
        return "real"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for t in range(self.k):
            out = self.mid(x.repeat(self.fold, 1, 1, 1) + t)
        return out


class _Undeclared(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


def _config(**embeddings) -> SimpleNamespace:
    block = {"enabled": True, **embeddings}
    diag = LoggingDiagnosticsConfigSchema.model_validate({"embeddings": block})
    return SimpleNamespace(logging=SimpleNamespace(diagnostics=diag))


def _batch(x: torch.Tensor, subjects: list[str], frac: float) -> dict:
    b, _, h, w = x.shape
    mask = torch.zeros(b, 1, h, w)
    mask.view(b, -1)[:, : int(frac * h * w)] = 1
    return {
        "input": x,
        "subject_id": subjects,
        "slice_index": torch.arange(b) + 10,
        "mask": mask,
    }


def _run_pass(capture: BottleneckEmbeddings, model: nn.Module, batches, split="val", it=5):
    session = capture.begin_pass(split, it)
    assert session is not None
    for batch in batches:
        with session.window():
            model(batch["input"])
        model(batch["input"])  # a forward outside the window (visual capture, held-out level)
        session.add(batch, batch["input"].shape[0])
    return session.finish()


def test_rows_equal_known_means_and_align_with_identifiers(tmp_path: Path) -> None:
    model = _Toy(k=3)
    capture = BottleneckEmbeddings.from_config(_config(), tmp_path, model, is_main=True)
    x1 = torch.arange(2 * 4 * 16, dtype=torch.float32).reshape(2, 4, 4, 4)
    x2 = -torch.ones(1, 4, 4, 4)
    path = _run_pass(capture, model, [_batch(x1, ["s1", "s2"], 0.25), _batch(x2, ["s3"], 0.5)])
    with np.load(path, allow_pickle=False) as z:
        feats = z["features"]
        expected = torch.cat([x1, x2]).add(2).mean(dim=(2, 3)).numpy()
        np.testing.assert_allclose(feats, expected, rtol=1e-6)
        assert z["subject_id"].tolist() == ["s1", "s2", "s3"]
        assert z["slice_index"].tolist() == ["10", "11", "10"]
        assert z["contrast"].tolist() == ["", "", ""]  # absent key -> empty, never guessed
        np.testing.assert_allclose(z["R"], [4.0, 4.0, 2.0])
        # Three calls inside each window; the call outside it is not counted.
        assert z["hook_calls"].tolist() == [3, 3, 3]
        assert str(z["module_path"]) == "mid" and str(z["pooling"]) == "spatial_mean"
        assert str(z["arm"]) == tmp_path.name
    assert path.name == "val_iter00000005.npz"


def test_max_samples_caps_rows_in_loader_order(tmp_path: Path) -> None:
    model = _Toy()
    capture = BottleneckEmbeddings.from_config(
        _config(max_samples=3), tmp_path, model, is_main=True
    )
    xs = [torch.full((2, 2, 2, 2), float(v)) for v in range(3)]
    path = _run_pass(capture, model, [_batch(x, ["a", "b"], 1.0) for x in xs])
    with np.load(path, allow_pickle=False) as z:
        assert z["features"][:, 0].tolist() == [0.0, 0.0, 1.0]


def test_every_n_passes_and_the_test_pass(tmp_path: Path) -> None:
    capture = BottleneckEmbeddings.from_config(
        _config(every_n_passes=2), tmp_path, _Toy(), is_main=True
    )
    taken = [capture.begin_pass("val", i) is not None for i in range(4)]
    assert taken == [True, False, True, False]
    assert capture.begin_pass("test", 9) is not None


def test_undeclared_model_raises_naming_the_class(tmp_path: Path) -> None:
    with pytest.raises(BottleneckNotDeclaredError, match="_Undeclared"):
        BottleneckEmbeddings.from_config(_config(), tmp_path, _Undeclared(), is_main=False)


def test_disabled_config_builds_nothing(tmp_path: Path) -> None:
    cfg = _config(enabled=False)
    assert BottleneckEmbeddings.from_config(cfg, tmp_path, _Undeclared(), is_main=True) is None


def test_compiled_generator_is_refused(tmp_path: Path) -> None:
    wrapper = nn.Module()
    wrapper._orig_mod = _Toy()
    with pytest.raises(RuntimeError, match=r"torch\.compile"):
        BottleneckEmbeddings.from_config(_config(), tmp_path, wrapper, is_main=True)


def test_ddp_style_wrapper_is_unwrapped(tmp_path: Path) -> None:
    wrapper = nn.Module()
    wrapper.module = _Toy()
    capture = BottleneckEmbeddings.from_config(_config(), tmp_path, wrapper, is_main=True)
    assert capture.module_path == "mid"


def test_batch_dim_mismatch_disables_with_stamped_reason(tmp_path: Path, caplog) -> None:
    model = _Toy(fold=2)  # guidance/coils folded into the batch axis
    capture = BottleneckEmbeddings.from_config(_config(), tmp_path, model, is_main=True)
    with caplog.at_level("ERROR"):
        path = _run_pass(capture, model, [_batch(torch.ones(2, 2, 2, 2), ["a", "b"], 1.0)])
    assert path is None
    assert "4 bottleneck rows for a validation batch of 2" in capture.disabled_reason
    assert any(r.levelname == "ERROR" for r in caplog.records)
    status = (tmp_path / "analysis" / "embeddings" / "status.json").read_text()
    assert "4 bottleneck rows" in status
    assert capture.begin_pass("val", 6) is None  # off for the rest of the run


def test_no_call_inside_the_window_disables(tmp_path: Path) -> None:
    capture = BottleneckEmbeddings.from_config(_config(), tmp_path, _Toy(), is_main=True)
    session = capture.begin_pass("val", 1)
    with session.window():
        pass
    session.add(_batch(torch.ones(1, 2, 2, 2), ["a"], 1.0), 1)
    assert "was not called" in capture.disabled_reason


def test_the_hook_is_removed_after_the_window(tmp_path: Path) -> None:
    model = _Toy()
    capture = BottleneckEmbeddings.from_config(_config(), tmp_path, model, is_main=True)
    session = capture.begin_pass("val", 1)
    with session.window():
        assert len(model.mid._forward_hooks) == 1
    assert len(model.mid._forward_hooks) == 0


def test_tensorboard_receives_one_row_per_sample(tmp_path: Path) -> None:
    model = _Toy()
    capture = BottleneckEmbeddings.from_config(_config(), tmp_path, model, is_main=True)
    session = capture.begin_pass("val", 7)
    batch = _batch(torch.ones(3, 2, 2, 2), ["a", "b", "c"], 1.0)
    with session.window():
        model(batch["input"])
    session.add(batch, 3)
    calls = []

    class _TB:
        def __bool__(self) -> bool:
            return True

        def embedding(self, mat, metadata, header, tag, step):
            calls.append((tuple(mat.shape), len(metadata), header, tag, step))

    session.finish(_TB())
    [(shape, n_meta, header, _tag, step)] = calls
    assert shape == (3, 2) and n_meta == 3 and header[-1] == "R" and step == 7


def test_embeddings_for_caches_per_strategy(tmp_path: Path) -> None:
    pipeline = SimpleNamespace(config=_config(), models={"generator": _Toy()})
    strategy = SimpleNamespace()
    first = embeddings_for(strategy, pipeline, tmp_path)
    assert first is not None and embeddings_for(strategy, pipeline, tmp_path) is first


class _Strategy:
    """Calls the toy generator inside validation_step, then once more (a later forward)."""

    def __init__(self, model: nn.Module, logging_cfg) -> None:
        self.model = model
        self.config = SimpleNamespace(logging=logging_cfg)

    def validation_step(self, input_batch, target_batch, batch_idx=0):
        self.model(input_batch)
        return {"val_loss": 0.5}

    def finalize_validation(self) -> dict:
        return {}


def test_run_validation_writes_the_pass(tmp_path: Path) -> None:
    """The production seam: ``_run_validation`` hooks, records and writes one npz."""
    from spectramr.pipelines.training.validation.run import _run_validation
    from tests.unit.pipelines.test_validation_fail_loud import _make_pipeline

    x = torch.arange(2 * 4 * 8 * 8, dtype=torch.float32).reshape(2, 4, 8, 8)
    batch = {"input": x, "target": x.clone(), "subject_id": ["a", "b"]}
    pipeline = _make_pipeline([batch])
    diag = _config(every_n_passes=1).logging.diagnostics
    pipeline.config.logging = pipeline.config.logging.model_copy(update={"diagnostics": diag})
    model = _Toy(k=2)
    pipeline.models = {"generator": model}
    strategy = _Strategy(model, pipeline.config.logging)
    _run_validation(
        pipeline,
        strategy,
        iteration=3,
        epoch=0,
        logging_service=None,
        output_paths={"run_output_dir": str(tmp_path)},
    )
    with np.load(tmp_path / "analysis" / "embeddings" / "val_iter00000003.npz") as z:
        np.testing.assert_allclose(z["features"], x.add(1).mean(dim=(2, 3)).numpy(), rtol=1e-6)
        assert z["subject_id"].tolist() == ["a", "b"] and z["hook_calls"].tolist() == [2, 2]
        assert np.isnan(z["R"]).all()  # no mask on the batch: unmeasured, never 1
    assert len(model.mid._forward_hooks) == 0


class _MisdeclaredToy(_Toy):
    def bottleneck_layout(self) -> str:
        return "interleaved_complex"  # but the output has an odd channel count


def test_a_capture_defect_does_not_fail_validation(tmp_path: Path) -> None:
    from spectramr.pipelines.training.validation.run import _run_validation
    from tests.unit.pipelines.test_validation_fail_loud import _make_pipeline

    x = torch.ones(2, 3, 8, 8)
    pipeline = _make_pipeline([{"input": x, "target": x.clone()}])
    diag = _config().logging.diagnostics
    pipeline.config.logging = pipeline.config.logging.model_copy(update={"diagnostics": diag})
    model = _MisdeclaredToy()
    pipeline.models = {"generator": model}
    strategy = _Strategy(model, pipeline.config.logging)
    metrics = _run_validation(
        pipeline,
        strategy,
        iteration=1,
        epoch=0,
        logging_service=None,
        output_paths={"run_output_dir": str(tmp_path)},
    )
    assert metrics  # the pass completed and was scored
    status = (tmp_path / "analysis" / "embeddings" / "status.json").read_text()
    assert "pooling failed" in status
    assert not list((tmp_path / "analysis" / "embeddings").glob("*.npz"))


def test_a_sweep_point_leaves_the_headline_embeddings_untouched(tmp_path: Path) -> None:
    from spectramr.infrastructure.training.sampler_sweep import sweep_point
    from spectramr.pipelines.training.validation.run import _run_validation
    from tests.unit.pipelines.test_validation_fail_loud import _make_pipeline

    x = torch.arange(2 * 4 * 8 * 8, dtype=torch.float32).reshape(2, 4, 8, 8)
    pipeline = _make_pipeline([{"input": x, "target": x.clone(), "subject_id": ["a", "b"]}])
    diag = _config().logging.diagnostics
    pipeline.config.logging = pipeline.config.logging.model_copy(update={"diagnostics": diag})
    model = _Toy(k=2)
    pipeline.models = {"generator": model}
    strategy = _Strategy(model, pipeline.config.logging)
    pipeline.data_loaders["test"] = pipeline.data_loaders["val"]
    kw = {"epoch": 0, "logging_service": None, "split": "test"}
    kw["output_paths"] = {"run_output_dir": str(tmp_path)}
    _run_validation(pipeline, strategy, iteration=3, **kw)
    out = tmp_path / "analysis" / "embeddings"
    headline = (out / "test_iter00000003.npz").read_bytes()
    with sweep_point(strategy, "nfe", 4.0):
        _run_validation(pipeline, strategy, iteration=3, **kw)
        _run_validation(pipeline, strategy, iteration=4, **kw)
    assert (out / "test_iter00000003.npz").read_bytes() == headline
    assert sorted(f.name for f in out.glob("*.npz")) == ["test_iter00000003.npz"]
