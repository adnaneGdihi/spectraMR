"""``PGGSReconstructionPipeline`` resolves its device through the shared policy."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tests.utils.tiny_children import module_as_child


class _Stub(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lin = torch.nn.Linear(2, 2)


def _pipeline(**kwargs):
    from spectramr.application.pipelines import pggs_pipeline

    with module_as_child(_Stub()) as node:
        return pggs_pipeline.PGGSReconstructionPipeline(pags=node, **kwargs)


def test_default_device_comes_from_the_resolver(monkeypatch) -> None:
    """Planted violation: a hard-coded ``cuda if available else cpu`` default
    never asks the policy; the spy must be reached."""
    from spectramr.core import compute_device

    seen: list[tuple] = []

    def _spy(requested, *, pipeline, source="unspecified"):
        seen.append((requested, pipeline, source))
        return SimpleNamespace(device="cpu", accelerated=False, source="test", cpu_opt_in=True)

    monkeypatch.setattr(compute_device, "resolve_torch_device", _spy)
    pipeline = _pipeline()
    assert seen == [(None, "pggs", "PGGSReconstructionPipeline")]
    assert pipeline.device == torch.device("cpu")


def test_an_explicit_device_is_honoured(monkeypatch) -> None:
    from spectramr.core import compute_device

    monkeypatch.setattr(
        compute_device,
        "resolve_torch_device",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("resolver must not run")),
    )
    pipeline = _pipeline(device=torch.device("cpu"))
    assert pipeline.device == torch.device("cpu")


def test_removed_bloch_and_divergence_keys_raise() -> None:
    import pytest

    pipeline = _pipeline(device=torch.device("cpu"))
    for key in ("tto_lambda_bloch", "tto_div_vel_indices"):
        with pytest.raises(ValueError, match="were removed"):
            pipeline(torch.zeros(1, 2, 4, 4), **{key: 1.0})


def test_sparsity_weight_is_read_and_validated() -> None:
    import pytest

    assert _pipeline(device=torch.device("cpu"), tto_lambda_sparsity=0.5).tto_lambda_sparsity == 0.5
    for bad in (-1.0, True, "0.1"):
        with pytest.raises(ValueError, match="tto_lambda_sparsity"):
            _pipeline(device=torch.device("cpu"), tto_lambda_sparsity=bad)


def test_declared_tto_knobs_are_the_forward_defaults(monkeypatch) -> None:
    from spectramr.application.pipelines import pggs_pipeline

    seen: dict = {}

    class _StopError(Exception):
        pass

    class _Spy:
        def __init__(self, **kw) -> None:
            seen.update(kw)
            raise _StopError

    monkeypatch.setattr(pggs_pipeline, "TestTimeOptimizer", _Spy)
    pipe = _pipeline(
        device=torch.device("cpu"),
        tto_steps=5, tto_lambda_knn=0.1, tto_knn_k=7, tto_lambda_sparsity=0.3,
    )
    import pytest

    with pytest.raises(_StopError):
        pipe(torch.zeros(1, 1, 4, 4))
    assert (seen["num_steps"], seen["lambda_knn"], seen["knn_k"], seen["lambda_sparsity"]) == (
        5, 0.1, 7, 0.3,
    )


def test_tto_knobs_are_validated_and_unknown_keys_refused() -> None:
    import pytest

    cpu = torch.device("cpu")
    for bad in ({"tto_steps": 0}, {"tto_knn_k": 1.5}, {"tto_lambda_knn": -1}, {"enable_tto": 1}):
        with pytest.raises(ValueError):
            _pipeline(device=cpu, **bad)
    with pytest.raises(TypeError):
        _pipeline(device=cpu, tto_bogus=1)


def test_the_judge_reads_the_class_the_factory_builds() -> None:
    from spectramr.infrastructure.builders.model_kwarg_relocations import misplaced_model_kwargs
    from tests.unit.infrastructure.builders.test_framework_wrapper_relocations import _settings

    good = {"enable_tto": True, "tto_steps": 5, "tto_lambda_knn": 0.1, "tto_knn_k": 5}
    assert not misplaced_model_kwargs(_settings("pggs_pipeline", good))
    assert "tto_bogus" in misplaced_model_kwargs(_settings("pggs_pipeline", {**good, "tto_bogus": 1}))
